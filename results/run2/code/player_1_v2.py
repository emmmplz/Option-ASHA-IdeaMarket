import torch
from torch.optim import Optimizer

_POLAR_SCHEDULE_5 = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (2.6000, -2.6000, 1.0000),
    (1.8750, -1.2500, 0.3750),
)


def _newton_schulz_polar_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step non-stationary quintic polar approximation using standard tensor ops."""
    X = G
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-2, -1)
        transposed = True
    X = X / (X.norm() + eps)
    for a, b, c in _POLAR_SCHEDULE_5:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class MARSPolarV2(Optimizer):
    """MARS-Polar v2: FP32 Variance-Reduced Nesterov + Polar-5 Schedule."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        beta1: float = 0.95,
        mars_gamma: float = 0.25,
        diff_clip: float = 0.5,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        adamw_lr: float = 3e-3,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            mars_gamma=mars_gamma,
            diff_clip=diff_clip,
            weight_decay=weight_decay,
            eps=eps,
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
            beta1 = group["beta1"]
            mars_gamma = group["mars_gamma"]
            diff_clip = group["diff_clip"]
            wd = group["weight_decay"]
            eps = group["eps"]
            adamw_lr = group["adamw_lr"]
            adamw_b1, adamw_b2 = group["adamw_betas"]
            adamw_eps = group["adamw_eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("MARSPolarV2 does not support sparse gradients")

                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    g_f = g.float()
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum"] = torch.zeros_like(g_f)
                        state["prev_grad"] = g_f.clone()

                    state["step"] += 1
                    step = state["step"]
                    m = state["momentum"]
                    prev_g = state["prev_grad"]

                    if step > 1:
                        diff = g_f.sub(prev_g)
                        g_norm = g_f.norm()
                        d_norm = diff.norm()
                        corr_scale = (diff_clip * g_norm / (d_norm + eps)).clamp(max=1.0)
                        diff.mul_(corr_scale)
                        g_vr = g_f.add(diff, alpha=mars_gamma)
                    else:
                        g_vr = g_f

                    prev_g.copy_(g_f)

                    m.mul_(beta1).add_(g_vr)
                    u = g_vr.add(m, alpha=beta1)

                    o = _newton_schulz_polar_5(u.to(dtype=p.dtype))

                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o, alpha=-lr * scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    step = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(adamw_b1).add_(g, alpha=1.0 - adamw_b1)
                    exp_avg_sq.mul_(adamw_b2).addcmul_(g, g, value=1.0 - adamw_b2)
                    bc1 = 1.0 - (adamw_b1 ** step)
                    bc2 = 1.0 - (adamw_b2 ** step)

                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    denom = (exp_avg_sq.sqrt() / (bc2 ** 0.5)).add_(adamw_eps)
                    p.addcdiv_(exp_avg, denom, value=-adamw_lr / bc1)

        return loss


def build_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return MARSPolarV2(
        params,
        lr=0.02,
        beta1=0.95,
        mars_gamma=0.25,
        diff_clip=0.5,
        weight_decay=0.01,
        eps=1e-8,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
    )
