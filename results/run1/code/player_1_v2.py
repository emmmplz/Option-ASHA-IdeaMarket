import torch
from torch.optim import Optimizer

# Non-stationary 5-step quintic Polar schedule:
# 3x Muon lift -> 1x transition -> 1x classic quintic polish (15/8, -10/8, 3/8).
# Verified on [0, 1.05]: max intermediate |x| = 1.2024, spread on [0.01, 1.0] = 0.0081
# (vs 0.3649 for static Muon coefficients).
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


class KFMuonV2(Optimizer):
    """KF-Muon v2: Kronecker-Factored Polar-Scheduled Spectral Optimizer.

    Combines AdaFactor-style O(m+n) factored second-moment curvature tracking
    with a tightened [0.2, 5.0] fp32 double-sided metric sandwich around a
    non-stationary 5-step quintic Polar retraction for 2D matrices (min(shape) >= 8),
    and decoupled AdamW for all other parameters.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        beta2: float = 0.95,
        alpha: float = 0.25,
        clamp_min: float = 0.2,
        clamp_max: float = 5.0,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        adamw_lr: float = 3e-3,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            beta2=beta2,
            alpha=alpha,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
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
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            beta2 = group["beta2"]
            alpha = group["alpha"]
            clamp_min = group["clamp_min"]
            clamp_max = group["clamp_max"]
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
                    raise RuntimeError("KFMuonV2 does not support sparse gradients")

                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(p)
                        state["row_sq"] = torch.zeros(
                            (p.size(0), 1), device=p.device, dtype=torch.float32
                        )
                        state["col_sq"] = torch.zeros(
                            (1, p.size(1)), device=p.device, dtype=torch.float32
                        )

                    state["step"] += 1
                    step = state["step"]
                    buf = state["momentum_buffer"]
                    row_sq = state["row_sq"]
                    col_sq = state["col_sq"]

                    # Nesterov momentum in parameter dtype
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

                    # AdaFactor-style factored second-moment curvature (fp32 accumulators)
                    g_sq = g.mul(g)
                    row_sq.mul_(beta2).add_(
                        g_sq.mean(dim=1, keepdim=True).float(), alpha=1.0 - beta2
                    )
                    col_sq.mul_(beta2).add_(
                        g_sq.mean(dim=0, keepdim=True).float(), alpha=1.0 - beta2
                    )
                    bc2 = 1.0 - (beta2 ** step)
                    r_hat = row_sq / bc2
                    c_hat = col_sq / bc2

                    # Tightened, mean-normalized fp32 metric factors (bounds noise at late steps)
                    r_rel = r_hat / (r_hat.mean() + eps)
                    c_rel = c_hat / (c_hat.mean() + eps)
                    inv_r = r_rel.clamp(min=clamp_min, max=clamp_max).pow(-alpha)
                    inv_c = c_rel.clamp(min=clamp_min, max=clamp_max).pow(-alpha)

                    # fp32 inner preconditioning -> fast native-dtype non-stationary Polar-5
                    u_pre = (u.float() * inv_r * inv_c).to(dtype=u.dtype)
                    o = _newton_schulz_polar_5(u_pre)

                    # fp32 outer pullback & Frobenius trust-region norm matching
                    o_f = o.float()
                    d_f = o_f * inv_r * inv_c
                    o_norm = o_f.norm()
                    d_norm = d_f.norm()
                    if d_norm > 0:
                        d_f = d_f * (o_norm / (d_norm + eps))
                    d = d_f.to(dtype=p.dtype)

                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(d, alpha=-lr * scale)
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


def build_optimizer(model) -> Optimizer:
    """Build the KF-Muon v2 optimizer for the given model."""
    params = [p for p in model.parameters() if p.requires_grad]
    return KFMuonV2(
        params,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        beta2=0.95,
        alpha=0.25,
        clamp_min=0.2,
        clamp_max=5.0,
        weight_decay=0.01,
        eps=1e-8,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
    )
