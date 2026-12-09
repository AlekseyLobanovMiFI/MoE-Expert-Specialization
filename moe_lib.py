"""
moe_lib.py — общий код проекта «Возникает ли специализация экспертов в MoE» (тема №50).

Здесь всё, чем пользуются ноутбуки всех четырёх экспериментов:
  * подготовка данных: смесь английского текста (WikiText-103) и Python-кода (CodeParrot);
  * модель: маленький GPT, в котором FFN-слои заменены на Mixture-of-Experts
    (роутинг как в Switch Transformer: каждый токен идёт к top-k экспертам, по умолчанию k = 1);
  * обучение с load-balancing loss;
  * сбор статистики роутинга и метрики специализации;
  * графики.

Ноутбуки подключают его так:
    import sys; sys.path.insert(0, PROJECT_DIR); import moe_lib
"""

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LIB_VERSION = 3                                # ноутбуки проверяют, что загружена нужная версия

DOMAINS = ["text", "code"]                     # порядок важен: индекс 0 — текст, 1 — код
DOMAIN_NAMES_RU = {"text": "текст", "code": "код"}


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # --- модель ---
    vocab_size: int = 50304          # GPT-2 токенизатор (50257), округлено вверх для скорости
    block_size: int = 256            # длина контекста в токенах
    n_layer: int = 4                 # число трансформерных блоков
    n_head: int = 4
    d_model: int = 256               # размер скрытого состояния
    d_ff: int = 1024                 # скрытый размер одного эксперта (= FFN dense-модели)
    n_experts: int = 8               # 0 → обычная dense-модель без MoE
    top_k: int = 1                   # сколько экспертов получает каждый токен (Switch: 1)
    aux_loss_coef: float = 0.01      # коэффициент load-balancing loss (как в Switch Transformer)
    dropout: float = 0.0
    # --- данные ---
    text_dataset: str = "Salesforce/wikitext"
    text_config: str = "wikitext-103-raw-v1"
    code_dataset: str = "codeparrot/codeparrot-clean-valid"
    train_tokens_per_domain: int = 12_000_000
    val_tokens_per_domain: int = 200_000
    # --- обучение ---
    batch_size: int = 32             # половина последовательностей — текст, половина — код
    max_steps: int = 3000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250            # как часто считать val loss и статистику роутинга
    eval_seqs: int = 256             # сколько val-последовательностей каждого типа при промежуточной оценке
    ckpt_steps: tuple = (0, 100, 250, 500, 1000, 2000, 3000)   # чекпоинты для анализа динамики
    seed: int = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

def get_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**9     # убираем предупреждение о длинных документах
    return tok


def _clean_wikitext(s):
    # в WikiText дефисы и разделители чисел записаны как " @-@ ", " @,@ ", " @.@ "
    return s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")


def _collect_tokens(texts, tok, limit, add_eos, flush_every=64):
    """Токенизирует поток документов, пока не наберётся `limit` токенов."""
    chunks, n, buf = [], 0, []

    def flush():
        nonlocal n
        for ids in tok(buf, add_special_tokens=False)["input_ids"]:
            if add_eos:
                ids = ids + [tok.eos_token_id]
            chunks.append(np.asarray(ids, dtype=np.uint16))
            n += len(ids)
        buf.clear()

    for t in texts:
        if not t or not t.strip():
            continue
        buf.append(t)
        if len(buf) >= flush_every:
            flush()
            if n >= limit:
                break
    if buf and n < limit:
        flush()
    arr = np.concatenate(chunks)[:limit]
    return arr


def prepare_data(data_dir, cfg, force=False):
    """Скачивает и токенизирует данные; результат кэшируется в data_dir (.npy, uint16).

    Возвращает словарь: {"text_train", "text_val", "code_train", "code_val"} → массивы токенов.
    """
    os.makedirs(data_dir, exist_ok=True)
    keys = [f"{d}_{s}" for d in DOMAINS for s in ("train", "val")]
    paths = {k: os.path.join(data_dir, f"{k}.npy") for k in keys}
    if not force and all(os.path.exists(p) for p in paths.values()):
        data = {k: np.load(p) for k, p in paths.items()}
        print("Данные загружены из кэша:", {k: f"{len(v):,}" for k, v in data.items()})
        return data

    from datasets import load_dataset
    tok = get_tokenizer()
    data = {}
    t0 = time.time()

    # Текст: WikiText-103 (статьи Википедии). Валидация — официальный validation split.
    val_stream = load_dataset(cfg.text_dataset, cfg.text_config, split="validation", streaming=True)
    data["text_val"] = _collect_tokens((_clean_wikitext(r["text"]) for r in val_stream),
                                       tok, cfg.val_tokens_per_domain, add_eos=False)
    train_stream = load_dataset(cfg.text_dataset, cfg.text_config, split="train", streaming=True)
    data["text_train"] = _collect_tokens((_clean_wikitext(r["text"]) for r in train_stream),
                                         tok, cfg.train_tokens_per_domain, add_eos=False)
    print(f"Текст готов за {time.time() - t0:.0f} с")

    # Код: Python-файлы с GitHub (CodeParrot). Первые файлы потока — валидация, дальше — train,
    # так что пересечений между ними нет. Слишком большие (часто сгенерированные) файлы пропускаем.
    code_stream = load_dataset(cfg.code_dataset, split="train", streaming=True)
    files_gen = (r["content"] for r in code_stream if len(r["content"]) < 50_000)
    data["code_val"] = _collect_tokens(files_gen, tok, cfg.val_tokens_per_domain, add_eos=True)
    data["code_train"] = _collect_tokens(files_gen, tok, cfg.train_tokens_per_domain, add_eos=True)
    print(f"Код готов за {time.time() - t0:.0f} с")

    for k, p in paths.items():
        np.save(p, data[k])
    print("Сохранено:", {k: f"{len(v):,}" for k, v in data.items()})
    return data


def get_batch(data, split, batch_size, block_size, device, rng):
    """Случайный батч: первая половина последовательностей — текст, вторая — код.

    Каждая последовательность целиком из одного источника, поэтому тип данных
    известен для каждого токена. Возвращает x, y и domain (B,) с индексами DOMAINS.
    """
    xs, ys, ds = [], [], []
    sizes = [batch_size // 2, batch_size - batch_size // 2]
    for d_i, (d, n) in enumerate(zip(DOMAINS, sizes)):
        arr = data[f"{d}_{split}"]
        ix = rng.integers(0, len(arr) - block_size - 1, size=n)
        xs.append(np.stack([arr[i:i + block_size] for i in ix]))
        ys.append(np.stack([arr[i + 1:i + 1 + block_size] for i in ix]))
        ds.append(np.full(n, d_i))
    x = torch.from_numpy(np.concatenate(xs).astype(np.int64)).to(device)
    y = torch.from_numpy(np.concatenate(ys).astype(np.int64)).to(device)
    dom = torch.from_numpy(np.concatenate(ds)).to(device)
    return x, y, dom


def eval_starts(arr_len, block_size, n_seqs):
    """Фиксированные (детерминированные) позиции val-последовательностей."""
    n_seqs = max(1, min(n_seqs, (arr_len - 1) // block_size))   # без перекрытий
    return np.linspace(0, arr_len - block_size - 1, n_seqs).astype(np.int64)


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FFN(nn.Module):
    """Обычный feed-forward слой. В MoE каждый эксперт — такой же FFN."""

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class MoELayer(nn.Module):
    """Mixture-of-Experts вместо FFN.

    1. Router — линейный слой d_model → n_experts — даёт каждому токену распределение
       вероятностей по экспертам (softmax).
    2. Токен отправляется к top_k экспертам с наибольшей вероятностью.
    3. Выход эксперта умножается на эту вероятность (gate) — так router получает градиент
       и учится выбирать экспертов.
    4. Load-balancing loss (Switch Transformer) штрафует неравномерную загрузку:
           aux = n_experts * Σ_e f_e * P_e,
       где f_e — доля токенов, отправленных к эксперту e, P_e — средняя вероятность e.
       При идеально равномерной загрузке aux = 1.

    Упрощение: ограничения ёмкости (capacity factor) нет, токены не отбрасываются.
    """

    def __init__(self, cfg):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([FFN(cfg.d_model, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_experts)])
        self.record = False          # если True — сохраняем выбор экспертов для анализа
        self.last_expert = None      # (B, T): первый (главный) выбранный эксперт для каждого токена
        self.last_probs = None       # (B, T, E): вероятности router

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        # router считаем в float32 для численной устойчивости (как советуют авторы Switch)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.router(x_flat.float())
            probs = logits.softmax(dim=-1)                            # (N, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)                 # (N, k)
        gate = top_p if self.top_k == 1 else top_p / top_p.sum(-1, keepdim=True)

        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            tok_idx, slot = (top_i == e).nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            y = expert(x_flat[tok_idx]) * gate[tok_idx, slot].unsqueeze(-1)
            out.index_add_(0, tok_idx, y.to(out.dtype))

        # load-balancing loss
        f = torch.bincount(top_i[:, 0], minlength=self.n_experts).float() / top_i.shape[0]
        P = probs.mean(dim=0)
        aux = self.n_experts * (f * P).sum()

        if self.record:
            self.last_expert = top_i[:, 0].view(B, T).detach()
            self.last_probs = probs.view(B, T, -1).detach()
        return out.view(B, T, C), aux


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.is_moe = cfg.n_experts > 0
        self.ffn = MoELayer(cfg) if self.is_moe else FFN(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        if self.is_moe:
            h, aux = self.ffn(self.ln2(x))
        else:
            h, aux = self.ffn(self.ln2(x)), x.new_zeros(())
        return x + h, aux


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight            # общие веса входа и выхода
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def moe_layers(self):
        return [b.ffn for b in self.blocks if b.is_moe]

    def set_record(self, flag):
        for m in self.moe_layers:
            m.record = flag
            if not flag:
                m.last_expert = m.last_probs = None

    def get_routing(self):
        """Список (по MoE-слоям) тензоров (B, T) с номером выбранного эксперта."""
        return [m.last_expert for m in self.moe_layers]

    def forward(self, idx, targets=None, reduction="mean"):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        aux_total = x.new_zeros(())
        for blk in self.blocks:
            x, aux = blk(x)
            aux_total = aux_total + aux
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   reduction=reduction)
            if reduction == "none":
                loss = loss.view(B, T)
        aux_mean = aux_total / max(1, len(self.moe_layers))
        return logits, loss, aux_mean


def count_params(model):
    """Всего параметров и сколько из них реально работает на один токен."""
    total = sum(p.numel() for p in model.parameters())
    emb = model.wte.weight.numel() + model.wpe.weight.numel()
    inactive = 0
    for m in model.moe_layers:
        per_expert = sum(p.numel() for p in m.experts[0].parameters())
        inactive += (m.n_experts - m.top_k) * per_expert
    return {
        "всего": total,
        "эмбеддинги": emb,
        "активных на токен": total - inactive,
        "активных без эмбеддингов": total - inactive - emb,
    }


def print_param_counts(model):
    for k, v in count_params(model).items():
        print(f"{k:>26}: {v / 1e6:6.2f} M")


# ---------------------------------------------------------------------------
# Сохранение / загрузка
# ---------------------------------------------------------------------------

def save_checkpoint(model, path, step):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()
          if k != "lm_head.weight"}            # общий с wte.weight, второй раз не храним
    torch.save({"model": sd, "cfg": asdict(model.cfg), "step": step}, path)


def load_checkpoint(path, device=None):
    device = device or get_device()
    ck = torch.load(path, map_location="cpu", weights_only=False)   # наши собственные файлы
    cfg_dict = ck["cfg"]
    cfg_dict["ckpt_steps"] = tuple(cfg_dict.get("ckpt_steps", ()))
    model = GPT(Config(**cfg_dict))
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
    sd.setdefault("lm_head.weight", sd["wte.weight"])
    model.load_state_dict(sd)
    return model.to(device).eval()


def load_run(run_dir, device=None):
    """Загружает финальную модель и историю обучения из папки эксперимента."""
    model = load_checkpoint(os.path.join(run_dir, "model_final.pt"), device)
    with open(os.path.join(run_dir, "history.json"), encoding="utf-8") as f:
        history = json.load(f)
    return model, history


# ---------------------------------------------------------------------------
# Оценка и статистика роутинга
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, data, n_seqs=256, batch_size=32, split="val"):
    """Val loss отдельно для текста и кода + счётчики роутинга.

    counts[l, d, e] — сколько токенов типа d MoE-слой l отправил к эксперту e
    (для top_k > 1 учитывается главный, первый выбранный эксперт).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    model.set_record(True)
    bs = model.cfg.block_size
    L, E = len(model.moe_layers), model.n_experts
    counts = np.zeros((L, len(DOMAINS), max(E, 1)), dtype=np.int64)
    losses = {}
    for d_i, d in enumerate(DOMAINS):
        arr = data[f"{d}_{split}"]
        starts = eval_starts(len(arr), bs, n_seqs)
        tot, n = 0.0, 0
        for b in range(0, len(starts), batch_size):
            st = starts[b:b + batch_size]
            x = torch.from_numpy(np.stack([arr[i:i + bs] for i in st]).astype(np.int64)).to(device)
            y = torch.from_numpy(np.stack([arr[i + 1:i + 1 + bs] for i in st]).astype(np.int64)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                _, loss, _ = model(x, y, reduction="none")
            tot += loss.sum().item()
            n += loss.numel()
            for l, r in enumerate(model.get_routing()):
                counts[l, d_i] += np.bincount(r.flatten().cpu().numpy(), minlength=E)
        losses[d] = tot / n
    model.set_record(False)
    model.train(was_training)
    return {"val_loss": losses, "counts": counts}


def _entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def routing_metrics(counts):
    """Метрики специализации по каждому MoE-слою.

    * entropy_<тип> — энтропия распределения по экспертам для токенов этого типа (бит).
      Максимум log2(E): токены размазаны по всем экспертам поровну.
    * usage_entropy — энтропия общей загрузки экспертов (насколько равномерно они используются).
    * specialization — индекс специализации = I(тип; эксперт) / H(тип), от 0 до 1.
      0 — router выбирает экспертов независимо от типа данных;
      1 — по номеру эксперта тип данных определяется однозначно (полное разделение).
    """
    out = []
    L, D, E = counts.shape
    for l in range(L):
        c = counts[l].astype(np.float64)
        p_de = c / c.sum()
        p_d, p_e = p_de.sum(1), p_de.sum(0)
        p_e_given_d = c / np.maximum(c.sum(1, keepdims=True), 1)
        h_e_given_d = [_entropy_bits(row) for row in p_e_given_d]
        h_cond = float(sum(p_d[i] * h_e_given_d[i] for i in range(D)))
        mi = _entropy_bits(p_e) - h_cond
        h_d = _entropy_bits(p_d)
        m = {"layer": l + 1, "specialization": mi / h_d if h_d > 0 else 0.0, "mi_bits": mi,
             "usage_entropy": _entropy_bits(p_e), "max_entropy": math.log2(E)}
        for i, d in enumerate(DOMAINS):
            m[f"entropy_{d}"] = h_e_given_d[i]
        out.append(m)
    return out


def expert_roles(counts, threshold=0.8):
    """Для каждого слоя: какая доля токенов каждого эксперта — код, и «роль» эксперта."""
    res = []
    code_i = DOMAINS.index("code")
    for l in range(counts.shape[0]):
        c = counts[l].astype(np.float64)
        tot = c.sum(0)
        share_code = np.divide(c[code_i], tot, out=np.full_like(tot, np.nan), where=tot > 0)
        roles = []
        for s in share_code:
            if np.isnan(s):
                roles.append("не используется")
            elif s >= threshold:
                roles.append("код")
            elif s <= 1 - threshold:
                roles.append("текст")
            else:
                roles.append("смешанный")
        res.append({"share_code": share_code, "load": tot / tot.sum(), "roles": roles})
    return res


def summary_text(counts):
    """Короткое текстовое описание результата по слоям (на русском)."""
    lines = []
    met = routing_metrics(counts)
    for m, r in zip(met, expert_roles(counts)):
        code_ex = [i for i, x in enumerate(r["roles"]) if x == "код"]
        text_ex = [i for i, x in enumerate(r["roles"]) if x == "текст"]
        unused = [i for i, x in enumerate(r["roles"]) if x == "не используется"]
        s = (f"Слой {m['layer']}: индекс специализации {m['specialization']:.2f}; "
             f"«кодовые» эксперты {code_ex or '—'}, «текстовые» {text_ex or '—'}")
        if unused:
            s += f", не используются {unused}"
        lines.append(s)
    return "\n".join(lines)


@torch.no_grad()
def routing_per_sequence(model, data, n_seqs=512, batch_size=32, split="val"):
    """Роутинг с детализацией по последовательностям.

    Возвращает seq_counts (N, L, E) — сколько токенов каждой val-последовательности
    каждый слой отправил к каждому эксперту, и labels (N,) — тип данных последовательности.
    Нужно для перестановочного теста: перемешиваем метки «текст/код» между
    последовательностями и смотрим, какой индекс специализации получается случайно.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    model.set_record(True)
    bs, E = model.cfg.block_size, model.n_experts
    seq_counts, labels = [], []
    for d_i, d in enumerate(DOMAINS):
        arr = data[f"{d}_{split}"]
        starts = eval_starts(len(arr), bs, n_seqs)
        for b in range(0, len(starts), batch_size):
            st = starts[b:b + batch_size]
            x = torch.from_numpy(np.stack([arr[i:i + bs] for i in st]).astype(np.int64)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(x)
            per_layer = [F.one_hot(r, E).sum(1) for r in model.get_routing()]   # L × (B, E)
            seq_counts.append(torch.stack(per_layer, 1).cpu().numpy())         # (B, L, E)
            labels.append(np.full(len(st), d_i))
    model.set_record(False)
    model.train(was_training)
    return np.concatenate(seq_counts), np.concatenate(labels)


def counts_from_sequences(seq_counts, labels):
    """(N, L, E) + метки → общий массив counts (L, D, E), как у evaluate()."""
    L, E = seq_counts.shape[1:]
    out = np.zeros((L, len(DOMAINS), E), dtype=np.int64)
    for d in range(len(DOMAINS)):
        out[:, d] = seq_counts[labels == d].sum(0)
    return out


def permutation_test(seq_counts, labels, n_perm=500, seed=0):
    """Значим ли индекс специализации или он мог получиться случайно.

    Метки «текст/код» случайно перемешиваются между последовательностями n_perm раз.
    Перемешиваем целые последовательности, а не отдельные токены, потому что токены
    одной последовательности зависимы. Возвращает по каждому слою: реальный индекс,
    среднее и 95-й перцентиль «случайного» индекса и p-value.
    """
    spec = lambda lab: np.array([m["specialization"] for m in
                                 routing_metrics(counts_from_sequences(seq_counts, lab))])
    real = spec(labels)
    rng = np.random.default_rng(seed)
    null = np.stack([spec(rng.permutation(labels)) for _ in range(n_perm)])
    p = (1 + (null >= real).sum(0)) / (n_perm + 1)
    return {"layer": list(range(1, len(real) + 1)), "real": real.tolist(),
            "null_mean": null.mean(0).tolist(), "null_q95": np.quantile(null, 0.95, axis=0).tolist(),
            "p_value": p.tolist()}


def evaluate_checkpoints(ckpt_dir, data, n_seqs=512, batch_size=32, device=None):
    """Оценивает все чекпоинты step_XXXXX.pt из папки: val loss и роутинг на каждом шаге."""
    files = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("step_") and f.endswith(".pt"))
    records = []
    for fname in files:
        model = load_checkpoint(os.path.join(ckpt_dir, fname), device)
        ev = evaluate(model, data, n_seqs=n_seqs, batch_size=batch_size)
        step = int(fname[5:10])
        rec = {"step": step, "val_loss_text": ev["val_loss"]["text"], "val_loss_code": ev["val_loss"]["code"],
               "counts": ev["counts"], "metrics": routing_metrics(ev["counts"])}
        records.append(rec)
        print(f"шаг {step:5d} | специализация по слоям " +
              " ".join(f"{m['specialization']:.2f}" for m in rec["metrics"]), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return records


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------

def lr_at(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * p)) * (cfg.lr - cfg.min_lr)


def make_optimizer(model, cfg):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=cfg.lr, betas=(0.9, 0.95))


def train_model(cfg, data, out_dir, device=None):
    """Обучает модель и сохраняет в out_dir:
        model_final.pt, history.json, config.json, ckpt/step_XXXXX.pt (для анализа динамики).
    history — список записей промежуточных оценок: val loss по типам, train loss,
    индекс специализации по слоям и полные счётчики роутинга.
    """
    device = device or get_device()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    set_seed(cfg.seed)
    model = GPT(cfg).to(device)
    opt = make_optimizer(model, cfg)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(cfg.seed)
    history, run_loss, run_aux, run_n = [], 0.0, 0.0, 0
    t0 = time.time()

    for step in range(cfg.max_steps + 1):
        if step in cfg.ckpt_steps:
            save_checkpoint(model, os.path.join(out_dir, "ckpt", f"step_{step:05d}.pt"), step)

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            ev = evaluate(model, data, n_seqs=cfg.eval_seqs, batch_size=cfg.batch_size)
            rec = {"step": step, "time_s": round(time.time() - t0, 1),
                   "train_loss": run_loss / run_n if run_n else None,
                   "aux_loss": run_aux / run_n if run_n else None,
                   "val_loss_text": ev["val_loss"]["text"], "val_loss_code": ev["val_loss"]["code"]}
            if cfg.n_experts > 0:
                rec["specialization"] = [m["specialization"] for m in routing_metrics(ev["counts"])]
                rec["counts"] = ev["counts"].tolist()
            history.append(rec)
            msg = (f"шаг {step:5d} | train {rec['train_loss'] or float('nan'):.3f} | "
                   f"val текст {rec['val_loss_text']:.3f} код {rec['val_loss_code']:.3f}")
            if cfg.n_experts > 0:
                msg += " | специализация по слоям " + " ".join(f"{s:.2f}" for s in rec["specialization"])
            print(msg + f" | {rec['time_s']:.0f} с", flush=True)
            run_loss, run_aux, run_n = 0.0, 0.0, 0

        if step == cfg.max_steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y, _ = get_batch(data, "train", cfg.batch_size, cfg.block_size, device, rng)
        with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
            _, loss, aux = model(x, y)
            total = loss + cfg.aux_loss_coef * aux
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        run_loss += loss.item()
        run_aux += float(aux)
        run_n += 1

    save_checkpoint(model, os.path.join(out_dir, "model_final.pt"), cfg.max_steps)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False)
    print(f"Готово за {(time.time() - t0) / 60:.1f} мин. Результаты: {out_dir}")
    return model.eval(), history


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------

def plot_training(history, save_path=None):
    import matplotlib.pyplot as plt
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    tr = [(h["step"], h["train_loss"]) for h in history if h["train_loss"] is not None]
    if tr:
        ax.plot(*zip(*tr), label="train (смесь)", color="gray", linestyle="--")
    ax.plot(steps, [h["val_loss_text"] for h in history], label="val: текст", marker="o", ms=3)
    ax.plot(steps, [h["val_loss_code"] for h in history], label="val: код", marker="o", ms=3)
    ax.set_xlabel("шаг обучения")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Кривые обучения")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_heatmaps(counts, title="", save_path=None, vmax=None, row_titles=None):
    """Главная картинка: для каждого слоя — доля токенов каждого типа у каждого эксперта.

    Строки — тип данных, столбцы — эксперты, в клетке — % токенов этого типа,
    ушедших к этому эксперту (сумма по строке = 100%).
    counts: (n_панелей, D, E). По умолчанию панели — слои; row_titles позволяет
    подписать их иначе (например, «шаг 500» при показе динамики одного слоя).
    """
    import matplotlib.pyplot as plt
    L, D, E = counts.shape
    met = routing_metrics(counts)
    probs = counts / np.maximum(counts.sum(2, keepdims=True), 1) * 100
    vmax = vmax or max(probs.max(), 100 / E * 2)
    fig, axes = plt.subplots(L, 1, figsize=(0.75 * E + 2, 1.5 * L + 0.8), squeeze=False,
                             constrained_layout=True)
    for l in range(L):
        ax = axes[l, 0]
        im = ax.imshow(probs[l], cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for d in range(D):
            for e in range(E):
                v = probs[l, d, e]
                ax.text(e, d, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.6 * vmax else "black")
        ax.set_yticks(range(D))
        ax.set_yticklabels([DOMAIN_NAMES_RU[d] for d in DOMAINS])
        ax.set_xticks(range(E))
        ax.set_xticklabels([f"эксп. {e}" for e in range(E)])
        ax.tick_params(axis="x", labelbottom=(l == L - 1))
        name = row_titles[l] if row_titles else f"Слой {l + 1}"
        ax.set_title(f"{name} · индекс специализации {met[l]['specialization']:.2f}", fontsize=10)
    fig.colorbar(im, ax=axes[:, 0].tolist(), label="% токенов типа", shrink=0.8)
    if title:
        fig.suptitle(title)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_expert_composition(counts, save_path=None):
    """Из чего «состоит» каждый эксперт: доля кода среди его токенов (по слоям)."""
    import matplotlib.pyplot as plt
    roles = expert_roles(counts)
    L, _, E = counts.shape
    fig, axes = plt.subplots(1, L, figsize=(3.2 * L, 3), sharey=True, squeeze=False)
    code_i = DOMAINS.index("code")
    overall = counts[:, code_i].sum() / counts.sum()
    for l in range(L):
        ax = axes[0, l]
        sc = np.nan_to_num(roles[l]["share_code"]) * 100
        ax.bar(range(E), sc, color="tab:orange", label="код")
        ax.bar(range(E), 100 - sc, bottom=sc, color="tab:blue", label="текст")
        ax.axhline(overall * 100, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(range(E))
        ax.set_xlabel("эксперт")
        ax.set_title(f"Слой {l + 1}")
        if l == 0:
            ax.set_ylabel("% токенов эксперта")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Состав экспертов (пунктир — доля кода во всех данных)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_specialization_dynamics(records, save_path=None):
    """Индекс специализации каждого слоя в зависимости от шага обучения."""
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in records]
    L = len(records[0]["metrics"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for l in range(L):
        ax.plot(steps, [r["metrics"][l]["specialization"] for r in records], marker="o", label=f"слой {l + 1}")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xticks(steps)
    ax.set_xticklabels([str(s) for s in steps], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("шаг обучения (логарифмическая шкала после 100)")
    ax.set_ylabel("индекс специализации")
    ax.set_title("Как специализация меняется во время обучения")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_loss_comparison(histories, save_path=None, from_step=500):
    """Val loss на тексте и на коде для нескольких моделей. histories: {название: history}.

    Первые шаги (до from_step) не показываем: там loss очень большой, и разница
    между моделями в конце обучения стала бы не видна. У панелей своя шкала по Y.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, d in zip(axes, DOMAINS):
        for name, hist in histories.items():
            pts = [(h["step"], h[f"val_loss_{d}"]) for h in hist if h["step"] >= from_step]
            ax.plot(*zip(*pts), marker="o", ms=3, label=name)
        ax.set_title(f"Val loss: {DOMAIN_NAMES_RU[d]}")
        ax.set_xlabel("шаг обучения")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cross-entropy loss")
    axes[1].legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_permutation(results, save_path=None):
    """Реальный индекс специализации против случайного уровня (перестановочный тест).

    results: {название модели: результат permutation_test}.
    """
    import matplotlib.pyplot as plt
    names = list(results)
    L = len(results[names[0]]["real"])
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(names):
        r = results[name]
        x = np.arange(L) + (i - (len(names) - 1) / 2) * w
        ax.bar(x, r["real"], width=w, label=name)
        ax.scatter(x, r["null_q95"], color="black", marker="_", s=300, zorder=3,
                   label="случайный уровень (95-й перцентиль)" if i == 0 else None)
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"слой {l + 1}" for l in range(L)])
    ax.set_ylabel("индекс специализации")
    ax.set_title("Специализация против случайного уровня")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Эксперимент 3: load-balancing loss
# ---------------------------------------------------------------------------

def load_stats(counts, dead_threshold=0.01):
    """Загрузка экспертов по слоям: доля токенов у самого загруженного эксперта
    и число «мёртвых» экспертов (получают меньше dead_threshold токенов)."""
    out = []
    for l in range(counts.shape[0]):
        load = counts[l].sum(0) / counts[l].sum()
        out.append({"layer": l + 1, "max_load": float(load.max()),
                    "dead_experts": int((load < dead_threshold).sum())})
    return out


def plot_expert_load(counts_by_run, save_path=None):
    """Загрузка экспертов для нескольких запусков (строки) и слоёв (столбцы).

    Высота столбика — доля всех токенов слоя у эксперта, цвет — из чего она состоит
    (оранжевое — код, синее — текст). Пунктир — идеально равномерная загрузка 1/E.
    """
    import matplotlib.pyplot as plt
    names = list(counts_by_run)
    L, _, E = counts_by_run[names[0]].shape
    code_i, text_i = DOMAINS.index("code"), DOMAINS.index("text")
    fig, axes = plt.subplots(len(names), L, figsize=(2.8 * L, 1.9 * len(names) + 0.6),
                             sharey=True, squeeze=False)
    for r, name in enumerate(names):
        c = counts_by_run[name].astype(np.float64)
        for l in range(L):
            ax = axes[r, l]
            tot = c[l].sum()
            code, text = c[l, code_i] / tot * 100, c[l, text_i] / tot * 100
            ax.bar(range(E), code, color="tab:orange", label="код")
            ax.bar(range(E), text, bottom=code, color="tab:blue", label="текст")
            ax.axhline(100 / E, color="black", linestyle="--", linewidth=1)
            ax.set_xticks(range(E))
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"Слой {l + 1}")
            if l == 0:
                ax.set_ylabel(f"{name}\n% токенов", fontsize=9)
            if r == len(names) - 1:
                ax.set_xlabel("эксперт")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Загрузка экспертов (пунктир — равномерная загрузка)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_coef_summary(summary, save_path=None):
    """Сводка по коэффициентам load-balancing loss.

    summary: список словарей {"coef", "metrics" (routing_metrics), "val_loss_text", "val_loss_code"}.
    Три панели: индекс специализации, равномерность загрузки и val loss — по коэффициентам.
    """
    import matplotlib.pyplot as plt
    labels = [str(s["coef"]) for s in summary]
    x = np.arange(len(summary))
    L = len(summary[0]["metrics"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for l in range(L):
        axes[0].plot(x, [s["metrics"][l]["specialization"] for s in summary], marker="o", label=f"слой {l + 1}")
        axes[1].plot(x, [s["metrics"][l]["usage_entropy"] / s["metrics"][l]["max_entropy"] for s in summary],
                     marker="o", label=f"слой {l + 1}")
    axes[0].set_title("Индекс специализации")
    axes[1].set_title("Равномерность загрузки\n(энтропия / максимум; 1 = идеально ровно)")
    axes[1].set_ylim(0, 1.05)
    for d in DOMAINS:
        axes[2].plot(x, [s[f"val_loss_{d}"] for s in summary], marker="o", label=DOMAIN_NAMES_RU[d])
    axes[2].set_title("Val loss")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("коэффициент load-balancing loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_history_specialization(histories, save_path=None):
    """Средний по слоям индекс специализации во время обучения для нескольких запусков."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, hist in histories.items():
        pts = [(h["step"], float(np.mean(h["specialization"]))) for h in hist if "specialization" in h]
        ax.plot(*zip(*pts), marker="o", ms=3, label=name)
    ax.set_xlabel("шаг обучения")
    ax.set_ylabel("индекс специализации (среднее по слоям)")
    ax.set_title("Динамика специализации при разных коэффициентах")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Эксперимент 4: анализ на уровне токенов, новые типы данных, демо
# ---------------------------------------------------------------------------

EXPERT_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948",
                 "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295"]


@torch.no_grad()
def route_ids(model, ids):
    """Роутинг для произвольной последовательности токенов.

    Длинные последовательности режутся на куски по block_size (каждый кусок модель видит
    отдельно, как при обучении). Возвращает массив (L, T) с номером эксперта для каждого
    токена в каждом MoE-слое.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    model.set_record(True)
    bs, L = model.cfg.block_size, len(model.moe_layers)
    out = []
    for s in range(0, len(ids), bs):
        x = torch.tensor([list(ids[s:s + bs])], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            model(x)
        out.append(torch.stack(model.get_routing())[:, 0].cpu().numpy())
    model.set_record(False)
    model.train(was_training)
    return np.concatenate(out, axis=1) if out else np.zeros((L, 0), dtype=np.int64)


@torch.no_grad()
def token_routing_table(model, data, n_seqs=512, batch_size=32, split="val"):
    """Для каждого val-токена: id токена, тип данных и выбранный эксперт в каждом слое.

    Возвращает tokens (N,), domains (N,), experts (L, N).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    model.set_record(True)
    bs = model.cfg.block_size
    toks, doms, exps = [], [], []
    for d_i, d in enumerate(DOMAINS):
        arr = data[f"{d}_{split}"]
        starts = eval_starts(len(arr), bs, n_seqs)
        for b in range(0, len(starts), batch_size):
            st = starts[b:b + batch_size]
            x_np = np.stack([arr[i:i + bs] for i in st]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(x)
            toks.append(x_np.reshape(-1))
            doms.append(np.full(x_np.size, d_i))
            exps.append(torch.stack(model.get_routing()).reshape(len(model.moe_layers), -1).cpu().numpy())
    model.set_record(False)
    model.train(was_training)
    return np.concatenate(toks), np.concatenate(doms), np.concatenate(exps, axis=1)


def _show_token(s):
    """Читаемое представление токена: пробелы, переносы и табы делаем видимыми."""
    return s.replace(" ", "␣").replace("\n", "⏎").replace("\t", "⇥")


def top_tokens_per_expert(tokens, experts, layer, tok, n_experts, k=8, min_count=30, min_share=0.5):
    """Самые частые токены каждого эксперта среди тех, что в основном (≥ min_share) уходят к нему.

    Возвращает список строк таблицы: эксперт, доля всех токенов слоя, примеры токенов
    в виде «токен (доля его появлений, ушедших к этому эксперту)».
    """
    ex = experts[layer]
    total = np.bincount(tokens, minlength=len(tok))
    rows = []
    for e in range(n_experts):
        mask = ex == e
        c = np.bincount(tokens[mask], minlength=len(tok))
        share = np.divide(c, total, out=np.zeros(len(c)), where=total > 0)
        ok = (total >= min_count) & (share >= min_share)
        idx = np.where(ok)[0]
        idx = idx[np.argsort(-c[idx])][:k]
        rows.append({"эксперт": e, "доля токенов слоя, %": round(mask.mean() * 100, 1),
                     "характерные токены": ", ".join(f"{_show_token(tok.decode([int(i)]))} ({share[i] * 100:.0f}%)"
                                                     for i in idx) or "—"})
    return rows


TOKEN_CATEGORIES = ["пробелы/переносы", "пунктуация/операторы", "число",
                    "ключевое слово Python", "слово/имя"]


def token_category(s):
    import keyword
    st = s.strip()
    if st == "":
        return "пробелы/переносы"
    if st in keyword.kwlist:
        return "ключевое слово Python"
    if st.isdigit():
        return "число"
    if any(ch.isalpha() for ch in st):
        return "слово/имя"
    return "пунктуация/операторы"


def vocab_categories(tok):
    """Категория для каждого id словаря (индекс в TOKEN_CATEGORIES)."""
    cat_idx = {c: i for i, c in enumerate(TOKEN_CATEGORIES)}
    return np.array([cat_idx[token_category(tok.decode([i]))] for i in range(len(tok))], dtype=np.int64)


def group_counts(group_ids, experts, n_groups, n_experts):
    """counts (L, G, E): сколько токенов каждой группы ушло к каждому эксперту в каждом слое."""
    L = experts.shape[0]
    out = np.zeros((L, n_groups, n_experts), dtype=np.int64)
    for l in range(L):
        np.add.at(out[l], (group_ids, experts[l]), 1)
    return out


def code_affinity(counts_groups, ref_counts):
    """Индекс «кодовости» роутинга для каждой группы токенов в каждом слое.

    Для каждого эксперта по основной модели известна доля кода среди его токенов P(код | e).
    Индекс группы = Σ_e P(e | группа) · P(код | e): насколько токены группы уходят к
    «кодовым» экспертам. Для токенов текста он низкий, для токенов кода высокий,
    а комментарии и новые типы данных оказываются где-то между ними.
    """
    code_i = DOMAINS.index("code")
    ref = ref_counts.astype(np.float64)
    p_code_e = np.divide(ref[:, code_i], ref.sum(1), out=np.full(ref[:, code_i].shape, 0.5),
                         where=ref.sum(1) > 0)                       # (L, E)
    g = counts_groups.astype(np.float64)
    p_e_g = g / np.maximum(g.sum(2, keepdims=True), 1)              # (L, G, E)
    return (p_e_g * p_code_e[:, None, :]).sum(2)                    # (L, G)


def label_python_source(src):
    """Разметка каждого символа Python-файла: 0 — код, 1 — комментарий,
    2 — docstring (строка, стоящая отдельной инструкцией), 3 — прочий строковый литерал.
    Возвращает None, если файл не разбирается токенизатором Python (например, Python 2).
    """
    import io
    import tokenize
    lines = src.split("\n")
    starts = np.cumsum([0] + [len(l) + 1 for l in lines])
    pos = lambda rc: int(starts[rc[0] - 1] + rc[1])
    labels = np.zeros(len(src), dtype=np.int8)
    prev = None
    skip = {tokenize.NL, tokenize.COMMENT, tokenize.ENCODING}
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.COMMENT:
                labels[pos(t.start):pos(t.end)] = 1
            elif t.type == tokenize.STRING:
                standalone = prev in (None, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
                labels[pos(t.start):pos(t.end)] = 2 if standalone else 3
            if t.type not in skip:
                prev = t.type
    except (tokenize.TokenError, IndentationError, SyntaxError, IndexError):
        return None
    return labels


CODE_PART_NAMES = ["код", "комментарии", "docstring", "строковые литералы"]


def code_parts_routing(model, tok, code_tokens, max_files=300, max_chars=20_000):
    """Разбивает val-код на файлы, размечает комментарии/docstring и считает роутинг.

    Возвращает counts (L, 4, E) для групп CODE_PART_NAMES и число разобранных файлов.
    """
    eos = tok.eos_token_id
    cuts = np.where(code_tokens == eos)[0]
    bounds = zip(np.r_[0, cuts[:-1] + 1], cuts)
    L, E = len(model.moe_layers), model.n_experts
    total = np.zeros((L, len(CODE_PART_NAMES), E), dtype=np.int64)
    n_ok = 0
    for a, b in bounds:
        if n_ok >= max_files:
            break
        src = tok.decode(code_tokens[a:b].tolist())[:max_chars]
        lab = label_python_source(src)
        if lab is None or len(src) < 200:
            continue
        enc = tok(src, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        tok_lab = np.array([lab[max(e - 1, s)] if e > s else 0 for s, e in offs], dtype=np.int64)
        ex = route_ids(model, ids)
        total += group_counts(tok_lab, ex, len(CODE_PART_NAMES), E)
        n_ok += 1
    return total, n_ok


NEW_TYPE_EXTENSIONS = {"Markdown": (".md",), "JSON": (".json",), "JavaScript": (".js",)}

_FALLBACK_SAMPLES = {
    "Markdown": ["# Installation\n\nTo install the package, run the following command:\n\n"
                 "```\npip install example\n```\n\n## Usage\n\n- Import the module\n- Call `run()` "
                 "with your config\n\nSee the [documentation](https://example.org) for **more details**.\n"],
    "JSON": ['{\n  "name": "example",\n  "version": "1.2.0",\n  "dependencies": {\n    "numpy": ">=1.20",\n'
             '    "requests": "^2.0"\n  },\n  "scripts": {"test": "pytest -q"},\n  "private": false\n}\n'],
    "JavaScript": ["function add(a, b) {\n  // складываем два числа\n  return a + b;\n}\n\n"
                   "const items = [1, 2, 3].map((x) => x * 2);\nconsole.log(items);\n"],
}


def collect_local_files(kind, max_files=150, max_chars=20_000,
                        roots=("/usr/local/lib", "/usr/lib/python3", "/usr/share")):
    """Ищет файлы нового типа (Markdown, JSON, JavaScript) на диске Colab — в установленных
    пакетах их много. Если не нашлось, возвращает встроенные короткие примеры.
    """
    import glob
    exts = NEW_TYPE_EXTENSIONS[kind]
    texts = []
    for root in roots:
        for ext in exts:
            for p in glob.iglob(os.path.join(root, "**", f"*{ext}"), recursive=True):
                try:
                    if not 500 < os.path.getsize(p) < 300_000:
                        continue
                    with open(p, encoding="utf-8") as f:
                        s = f.read(max_chars)
                except (OSError, UnicodeDecodeError):
                    continue
                lines = s.split("\n")
                if len(s) / max(1, len(lines)) > 200:      # минифицированные файлы в одну строку
                    continue
                texts.append(s)
                if len(texts) >= max_files:
                    return texts
    return texts or _FALLBACK_SAMPLES[kind]


def texts_routing(model, tok, texts):
    """Суммарные counts (L, E) роутинга для списка текстов."""
    L, E = len(model.moe_layers), model.n_experts
    total = np.zeros((L, E), dtype=np.int64)
    for s in texts:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        ex = route_ids(model, ids)
        for l in range(L):
            total[l] += np.bincount(ex[l], minlength=E)
    return total


def plot_group_heatmap(counts_groups, group_names, layer, title="", save_path=None):
    """Heatmap «группа токенов × эксперт» для одного слоя: % токенов группы у каждого эксперта."""
    import matplotlib.pyplot as plt
    c = counts_groups[layer].astype(np.float64)
    p = c / np.maximum(c.sum(1, keepdims=True), 1) * 100
    G, E = p.shape
    fig, ax = plt.subplots(figsize=(0.8 * E + 3, 0.5 * G + 1.3))
    vmax = max(p.max(), 100 / E * 2)
    im = ax.imshow(p, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for g in range(G):
        for e in range(E):
            ax.text(e, g, f"{p[g, e]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if p[g, e] > 0.6 * vmax else "black")
    ax.set_yticks(range(G))
    ax.set_yticklabels(group_names)
    ax.set_xticks(range(E))
    ax.set_xticklabels([f"эксп. {e}" for e in range(E)])
    ax.set_title(title or f"Слой {layer + 1}")
    fig.colorbar(im, ax=ax, label="% токенов группы")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_code_affinity(affinity, group_names, title="", save_path=None):
    """Индекс «кодовости» роутинга (L, G): группы по слоям."""
    import matplotlib.pyplot as plt
    L, G = affinity.shape
    w = 0.8 / G
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * L + 2), 4))
    for g in range(G):
        ax.bar(np.arange(L) + (g - (G - 1) / 2) * w, affinity[:, g], width=w, label=group_names[g])
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"слой {l + 1}" for l in range(L)])
    ax.set_ylabel("индекс «кодовости» роутинга")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_title(title or "К каким экспертам уходят токены: «текстовым» (0) или «кодовым» (1)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=min(G, 3))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def routing_html(model, tok, text, layer, roles=None, max_tokens=1024):
    """HTML-разметка текста: каждый токен подсвечен цветом своего эксперта в выбранном слое."""
    import html
    ids = tok(text, add_special_tokens=False)["input_ids"][:max_tokens]
    ex = route_ids(model, ids)[layer]
    E = model.n_experts
    spans = []
    for i, e in zip(ids, ex):
        s = html.escape(tok.decode([int(i)]))
        spans.append(f'<span title="эксперт {e}" style="background:{EXPERT_COLORS[e % len(EXPERT_COLORS)]}55;'
                     f'border-bottom:2px solid {EXPERT_COLORS[e % len(EXPERT_COLORS)]}">{s}</span>')
    legend = " ".join(
        f'<span style="background:{EXPERT_COLORS[e % len(EXPERT_COLORS)]}55;border-bottom:2px solid '
        f'{EXPERT_COLORS[e % len(EXPERT_COLORS)]};padding:0 4px">эксп. {e}'
        f'{" · " + roles[e] if roles else ""}</span>' for e in range(E))
    return (f'<div style="font-family:monospace;font-size:13px">'
            f'<div style="margin-bottom:6px">Слой {layer + 1}. {legend}</div>'
            f'<pre style="white-space:pre-wrap;line-height:1.6">{"".join(spans)}</pre></div>')


def make_demo(model, tok, roles_by_layer, default_layer=0, examples=None):
    """Gradio-демо: вводишь текст или код и видишь, к какому эксперту ушёл каждый токен.

    roles_by_layer — список (по слоям) списков ролей экспертов из expert_roles().
    Цвет токена — номер эксперта; роли экспертов выбранного слоя выводятся строкой ниже.
    """
    import gradio as gr
    L, E = len(model.moe_layers), model.n_experts
    color_map = {f"эксп. {e}": EXPERT_COLORS[e % len(EXPERT_COLORS)] for e in range(E)}

    def roles_md(l):
        return (f"**Роли экспертов в слое {l + 1}:** " +
                ", ".join(f"{e} — {roles_by_layer[l][e]}" for e in range(E)))

    def analyze(text, layer):
        l = int(layer) - 1
        ids = tok(text, add_special_tokens=False)["input_ids"][:1024]
        if not ids:
            return [], roles_md(l)
        ex = route_ids(model, ids)[l]
        return [(tok.decode([int(i)]), f"эксп. {int(e)}") for i, e in zip(ids, ex)], roles_md(l)

    with gr.Blocks(title="Роутинг токенов в MoE") as demo:
        gr.Markdown("## К какому эксперту уходит каждый токен\n"
                    "Вставьте текст или код и выберите слой. Цвет токена — номер эксперта, "
                    "к которому его отправил router.")
        with gr.Row():
            inp = gr.Textbox(lines=12, label="Текст или код", value=(examples or [""])[0])
            with gr.Column():
                layer = gr.Slider(1, L, step=1, value=default_layer + 1, label="MoE-слой")
                btn = gr.Button("Разобрать", variant="primary")
        out = gr.HighlightedText(label="Роутинг", color_map=color_map, combine_adjacent=False, show_legend=True)
        roles = gr.Markdown(roles_md(default_layer))
        btn.click(analyze, [inp, layer], [out, roles])
        layer.change(analyze, [inp, layer], [out, roles])
        if examples:
            gr.Examples(examples=[[e] for e in examples], inputs=inp)
    return demo
