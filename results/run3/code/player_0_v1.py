import math
import torch
from torch.optim import Optimizer


_CHEB_FP2_COEFFS = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (2.5000, -2.0000, 0.5000),
    (1.8750, -1.2500, 0.3750),
)


class AlignMuon(Optimizer):
    """Momentum-Gradient Alignment-Gated Muon with Exact-FP2 Polish."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        align_gain: float = 0.30,
        align_min: float = 0.70,
        align_max: float = 1.20,
        adamw_betas=(0.9, 0.999),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.01,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            align_gain=align_gain,
            align_min=align_min,
            align_max=align_max,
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
            align_gain = group["align_gain"]
            align_min = group["align_min"]
            align_max = group["align_max"]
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

                    g_bf = g.to(torch.bfloat16)
                    b_bf = buf.to(torch.bfloat16)
                    dot = (g_bf * b_bf).sum()
                    gn = g_bf.norm()
                    bn = b_bf.norm()
                    rho = (dot / (gn * bn + 1e-6)).clamp(-1.0, 1.0)
                    align_scale = (1.0 + align_gain * rho).clamp(align_min, align_max)

                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

                    transposed = u.size(0) > u.size(1)
                    x = u.transpose(-2, -1) if transposed else u
                    x = x.to(torch.bfloat16)

                    x = x / (x.norm() * 1.02 + 1e-7)

                    for a, b, c in _CHEB_FP2_COEFFS:
                        a_mat = x @ x.transpose(-2, -1)
                        b_mat = b * a_mat + c * (a_mat @ a_mat)
                        x = a * x + b_mat @ x

                    if transposed:
                        x = x.transpose(-2, -1)

                    aspect_scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    eff_step = (-lr * aspect_scale) * align_scale.to(p.dtype)
                    p.add_(x.to(p.dtype) * eff_step)
                else:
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


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return AlignMuon(
        params,
        lr=0.02,
        adamw_lr=3e-3,
        momentum=0.95,
        align_gain=0.30,
        align_min=0.70,
        align_max=1.20,
        adamw_betas=(0.9, 0.999),
        adamw_eps=1e-8,
        weight_decay=0.01,
        nesterov=True,
    )
