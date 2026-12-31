import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import time
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(preferred: str = "auto") -> torch.device:
    if preferred == "xpu" or (preferred == "auto" and hasattr(torch, "xpu") and torch.xpu.is_available()):
        return torch.device("xpu")
    if preferred == "cuda" or (preferred == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


class SyntheticMultiClassDataset:
    """
    Ill-conditioned online synthetic sequence classification task (~0.45M param 2-layer Transformer).
    Uses a fixed non-linear teacher with high SNR (Bayes loss ~0.80) and deterministic online
    training batches so optimizers are evaluated purely on optimization speed & generalization
    without label-noise memorization. Strictly separated into online train / val_sandbox / held_out_test.
    """

    def __init__(
        self,
        n_val: int = 4096,
        n_test: int = 4096,
        seq_len: int = 16,
        input_dim: int = 64,
        n_classes: int = 16,
        data_seed: int = 2026,
        temperature: float = 4.0,
    ):
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.data_seed = data_seed
        self.temperature = temperature

        g = torch.Generator().manual_seed(data_seed)

        # Ill-conditioned feature spectrum (condition number ~ 100) so preconditioning/orthogonalization matters
        eigvals = torch.logspace(0.7, -1.3, input_dim)
        q_mat, _ = torch.linalg.qr(torch.randn(input_dim, input_dim, generator=g))
        self.cov_sqrt_t = (q_mat * eigvals.unsqueeze(0)).T.contiguous()

        # Fixed non-linear teacher weights
        self.w_q = (torch.randn(input_dim, 32, generator=g) / math.sqrt(input_dim)).contiguous()
        self.w_k = (torch.randn(input_dim, 32, generator=g) / math.sqrt(input_dim)).contiguous()
        self.w_v = (torch.randn(input_dim, 64, generator=g) / math.sqrt(input_dim)).contiguous()
        self.w_h = (torch.randn(64, 64, generator=g) / math.sqrt(64)).contiguous()
        self.w_out = (torch.randn(64, n_classes, generator=g) / math.sqrt(64)).contiguous()
        self.w_skip = (torch.randn(input_dim, n_classes, generator=g) / math.sqrt(input_dim)).contiguous()

        # Pre-generate fixed validation and held-out test splits
        g_val = torch.Generator().manual_seed(data_seed + 101)
        self.x_val, self.y_val = self.sample_batch_cpu(n_val, g_val)
        g_test = torch.Generator().manual_seed(data_seed + 202)
        self.x_test, self.y_test = self.sample_batch_cpu(n_test, g_test)

    @torch.no_grad()
    def sample_batch_cpu(self, batch_size: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = torch.randn(batch_size, self.seq_len, self.input_dim, generator=gen)
        x = raw @ self.cov_sqrt_t
        q = x @ self.w_q
        k = x @ self.w_k
        v = F.gelu(x @ self.w_v)
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(32.0), dim=-1)
        pooled = (attn @ v).mean(dim=1)
        hidden = F.gelu(pooled @ self.w_h)
        skip = torch.tanh(x.mean(dim=1)) @ self.w_skip
        logits = 2.0 * (hidden @ self.w_out) + 1.0 * skip
        # Normalize logits std for predictable Bayes entropy (~0.85)
        logits = logits / (logits.std(dim=-1, keepdim=True) + 1e-6)
        probs = F.softmax(logits * self.temperature, dim=-1)
        y = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        return x.contiguous(), y.contiguous()

    def make_device_teacher(self, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "cov_sqrt_t": self.cov_sqrt_t.to(device),
            "w_q": self.w_q.to(device),
            "w_k": self.w_k.to(device),
            "w_v": self.w_v.to(device),
            "w_h": self.w_h.to(device),
            "w_out": self.w_out.to(device),
            "w_skip": self.w_skip.to(device),
        }

    @torch.no_grad()
    def sample_batch_device(
        self,
        batch_size: int,
        gen_cpu: torch.Generator,
        teacher: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Sample base Gaussian on CPU generator for exact cross-device determinism, compute teacher on device
        raw = torch.randn(batch_size, self.seq_len, self.input_dim, generator=gen_cpu).to(device, non_blocking=True)
        u = torch.rand(batch_size, self.n_classes, generator=gen_cpu).to(device, non_blocking=True)
        x = raw @ teacher["cov_sqrt_t"]
        q = x @ teacher["w_q"]
        k = x @ teacher["w_k"]
        v = F.gelu(x @ teacher["w_v"])
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(32.0), dim=-1)
        pooled = (attn @ v).mean(dim=1)
        hidden = F.gelu(pooled @ teacher["w_h"])
        skip = torch.tanh(x.mean(dim=1)) @ teacher["w_skip"]
        logits = 2.0 * (hidden @ teacher["w_out"]) + 1.0 * skip
        logits = logits / (logits.std(dim=-1, keepdim=True) + 1e-6)
        # Gumbel-max trick for fast, deterministic categorical sampling on XPU
        gumbel = -torch.log(-torch.log(u.clamp(min=1e-7, max=1.0 - 1e-7)))
        y = (logits * self.temperature + gumbel).argmax(dim=-1)
        return x, y


class SmallTransformerClassifier(nn.Module):
    """~0.45M parameter 2-layer Transformer classifier for Benchmark A."""

    def __init__(
        self,
        input_dim: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        n_classes: int = 16,
        seq_len: int = 16,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x) + self.pos_emb
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.head(h)


def evaluate_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    use_amp: bool = True,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = x.size(0)
    amp_device = device.type if device.type in ("xpu", "cuda") else "cpu"
    amp_enabled = use_amp and device.type in ("xpu", "cuda")

    with torch.no_grad():
        for start in range(0, total_n, batch_size):
            xb = x[start : start + batch_size].to(device, non_blocking=True)
            yb = y[start : start + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb, reduction="sum")
            total_loss += float(loss.item())
            total_correct += int((logits.argmax(dim=-1) == yb).sum().item())
    model.train()
    return total_loss / total_n, total_correct / total_n


def _lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_ratio + (1.0 - min_ratio) * cosine


def train_and_eval(
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer],
    dataset: SyntheticMultiClassDataset,
    steps: int,
    seed: int = 42,
    batch_size: int = 256,
    device_pref: str = "auto",
    max_wall_seconds: Optional[float] = None,
    eval_held_out: bool = False,
    checkpoints: Optional[Tuple[int, ...]] = None,
    schedule_total_steps: int = 3200,
) -> Dict:
    """
    Train SmallTransformerClassifier on deterministic online synthetic batches.
    Uses a fixed 3200-step warmup+cosine LR horizon so rung prefixes (r0/r1/r2)
    follow the exact same trajectory as r3.
    """
    torch.manual_seed(seed)
    device = get_device(device_pref)
    if device.type == "xpu":
        torch.xpu.manual_seed_all(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = SmallTransformerClassifier().to(device)
    optimizer = optimizer_factory(model)
    base_lrs = [g.get("lr", 1e-3) for g in optimizer.param_groups]
    base_adamw_lrs = [g.get("adamw_lr", None) for g in optimizer.param_groups]

    amp_device = device.type if device.type in ("xpu", "cuda") else "cpu"
    amp_enabled = device.type in ("xpu", "cuda")

    teacher = dataset.make_device_teacher(device)
    x_val = dataset.x_val.to(device)
    y_val = dataset.y_val.to(device)

    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    ckpt_set = set(checkpoints) if checkpoints else set()
    rung_history: Dict[int, Dict[str, float]] = {}

    if device.type == "xpu":
        torch.xpu.synchronize()
    t0 = time.perf_counter()

    steps_completed = 0
    timed_out = False
    diverged = False
    last_train_loss = float("nan")
    horizon = max(schedule_total_steps, steps)

    for step in range(1, steps + 1):
        mult = _lr_multiplier(step, horizon)
        for idx_g, g in enumerate(optimizer.param_groups):
            if "lr" in g:
                g["lr"] = base_lrs[idx_g] * mult
            if base_adamw_lrs[idx_g] is not None:
                g["adamw_lr"] = base_adamw_lrs[idx_g] * mult

        xb, yb = dataset.sample_batch_device(batch_size, gen, teacher, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_device, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb)

        if not torch.isfinite(loss):
            diverged = True
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        steps_completed = step
        last_train_loss = float(loss.item())

        if step in ckpt_set:
            if device.type == "xpu":
                torch.xpu.synchronize()
            val_loss, val_acc = evaluate_split(model, x_val, y_val, device)
            rung_history[step] = {
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        if max_wall_seconds is not None and (time.perf_counter() - t0) >= max_wall_seconds:
            timed_out = True
            break

    if device.type == "xpu":
        torch.xpu.synchronize()
    elapsed = time.perf_counter() - t0

    if diverged:
        val_loss, val_acc = 99.0, 0.0
        test_loss, test_acc = (99.0, 0.0) if eval_held_out else (None, None)
    else:
        val_loss, val_acc = evaluate_split(model, x_val, y_val, device)
        if eval_held_out:
            x_test = dataset.x_test.to(device)
            y_test = dataset.y_test.to(device)
            test_loss, test_acc = evaluate_split(model, x_test, y_test, device)
        else:
            test_loss, test_acc = None, None

    result = {
        "device": str(device),
        "steps_requested": steps,
        "steps_completed": steps_completed,
        "timed_out": timed_out,
        "diverged": diverged,
        "elapsed_sec": round(elapsed, 3),
        "last_train_loss": round(last_train_loss, 6) if math.isfinite(last_train_loss) else None,
        "val_loss": round(val_loss, 6),
        "val_acc": round(val_acc, 6),
        "test_loss": round(test_loss, 6) if test_loss is not None else None,
        "test_acc": round(test_acc, 6) if test_acc is not None else None,
        "rung_history": rung_history,
    }
    if device.type == "xpu":
        torch.xpu.empty_cache()
    return result
