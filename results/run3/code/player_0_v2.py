import math
import torch
from torch.optim import Optimizer


# Fast-lift 5-step Polar quintic schedule (a_k, b_k, c_k).
# Fixes v1's over-damped ill-conditioned tail (s=0.001: 0.475 vs 0.190 in v1;
# s=0.005: 1.111 vs 0.784 in v1) while flattening [0.01, 1/1.03] into
# [0.978, 1.032] (spread 0.054 vs 0.453 for Muon) with max intermediate 1.273.
_FASTLIFT_POLAR5_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


class AlignMuonV2(Optimizer):
    """Lean Fast-Lift Polar-5 Muon with 1.03 Frobenius Safety Margin (v2)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        frob_margin: float = 1.03,
        adamw_betas=(0.9, 0.999),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.01,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            frob_margin=frob_margin,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            nesterov=nesterov,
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
            adamw_lr = group["adamw_lr"]
            momentum = group["momentum"]
            frob_margin = group["frob_margin"]
            b1, b2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(g)

                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

                    # Transpose so Gram matrix A = X @ X^T is always min(m,n) x min(m,n)
                    transposed = u.size(0) > u.size(1)
                    x = u.transpose(-2, -1) if transposed else u
                    x = x.to(torch.bfloat16)

                    # 3% Frobenius safety margin guarantees s_0 <= 0.971 in bf16
                    x = x / (x.norm() * frob_margin + 1e-7)

                    # Fast-lift 5-step Polar quintic in bf16 (exact 15 matmuls, no sync)
                    for a, b, c in _FASTLIFT_POLAR5_COEFFS:
                        a_mat = x @ x.transpose(-2, -1)
                        b_mat = b * a_mat + c * (a_mat @ a_mat)
                        x = a * x + b_mat @ x

                    if transposed:
                        x = x.transpose(-2, -1)

                    aspect_scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(x.to(p.dtype), alpha=-lr * aspect_scale)
                else:
                    # Decoupled AdamW for 1D / small parameters
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                    exp_avg_sq.mul_(b2).add_(g * g, alpha=1.0 - b2)

                    bc1 = 1.0 - (b1 ** t)
                    bc2 = 1.0 - (b2 ** t)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = adamw_lr / bc1

                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_(exp_avg / denom, alpha=-step_size)

        return loss


def build_optimizer(model: torch.nn.Module, lr: float = 0.02, weight_decay: float = 0.01) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return AlignMuonV2(
        params,
        lr=lr,
        adamw_lr=3e-3,
        momentum=0.95,
        frob_margin=1.03,
        adamw_betas=(0.9, 0.999),
        adamw_eps=1e-8,
        weight_decay=weight_decay,
        nesterov=True,
    )
