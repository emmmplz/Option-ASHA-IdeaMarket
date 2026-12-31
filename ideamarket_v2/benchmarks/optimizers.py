import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Uses bfloat16 on XPU/CUDA for XMX/TensorCore speed, and float32 on CPU.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    use_bf16 = G.device.type in ("xpu", "cuda")
    X = G.to(torch.bfloat16) if use_bf16 else G.float()
    X = X / (X.norm() + eps)
    transposed = False
    if G.size(-2) > G.size(-1):
        X = X.transpose(-2, -1)
        transposed = True
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


class Muon(Optimizer):
    """
    Muon optimizer (MomentUm Orthogonalized by Newton-schulz) for 2D weight matrices,
    with built-in AdamW fallback for 1D parameters (biases, LayerNorm, embeddings).
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            adamw_lr = group["adamw_lr"]
            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    # Muon update for 2D matrices
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        g_eff = g.add(buf, alpha=momentum)
                    else:
                        g_eff = buf
                    update = zeropower_via_newtonschulz5(g_eff, steps=ns_steps)
                    # Scale by sqrt(max(1, rows/cols)) per Muon convention
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                else:
                    # AdamW update for 1D / small params
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = adamw_lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


class SignSGD(Optimizer):
    """Simple SignSGD with momentum for Phase 1 proxy-correlation diversity."""

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.9, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, m, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(m).add_(g, alpha=1.0 - m)
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(buf.sign(), alpha=-lr)
        return loss


class Lion(Optimizer):
    """Lion optimizer for Phase 1 proxy-correlation diversity."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.99), weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(g)
                m = st["m"]
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                update = m.mul(b1).add(g, alpha=1.0 - b1).sign()
                p.add_(update, alpha=-lr)
                m.mul_(b2).add_(g, alpha=1.0 - b2)
        return loss
