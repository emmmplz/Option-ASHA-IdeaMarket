import math
import torch
from torch.optim import Optimizer


_POLAR_EXPRESS_5 = (
    (8.156554507637, -22.4832929255779, 15.8787699152074),
    (4.0429299351667, -2.8089174659087, 0.5000178451051),
    (3.8916678022926, -2.7724841532176, 0.5060648178503),
    (3.2857536577556, -2.3681294933425, 0.4644902423300),
    (2.3465413258596, -1.7097828382687, 0.4232355116930),
)


def _polar_express_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Non-stationary 5-step quintic polar orthogonalization (matmul/add/norm only)."""
    work_dtype = torch.bfloat16 if G.dtype == torch.bfloat16 else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm().clamp_min(eps) * 1.01)
    for a, b, c in _POLAR_EXPRESS_5:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class PolarTrustEQ(Optimizer):
    """Equilibrated Non-Stationary PolarTrust Optimizer with Row-Wise SNR Gating."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2_eq: float = 0.98,
        eq_power: float = 0.25,
        eq_clamp=(0.5, 2.0),
        weight_decay: float = 0.015,
        tr_min: float = 0.65,
        tr_max: float = 1.15,
        max_rel_step: float = 0.25,
        adamw_lr: float = 3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd: float = 0.01,
        eps: float = 1e-8,
        ns_eps: float = 1e-7,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2_eq=beta2_eq,
            eq_power=eq_power,
            eq_clamp=eq_clamp,
            weight_decay=weight_decay,
            tr_min=tr_min,
            tr_max=tr_max,
            max_rel_step=max_rel_step,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_wd=adamw_wd,
            eps=eps,
            ns_eps=ns_eps,
            _init_lr=lr,
            _init_adamw_lr=adamw_lr,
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
            mu = group["momentum"]
            beta2_eq = group["beta2_eq"]
            eq_power = group["eq_power"]
            eq_lo, eq_hi = group["eq_clamp"]
            wd = group["weight_decay"]
            tr_min = group["tr_min"]
            tr_max = group["tr_max"]
            max_rel_step = group["max_rel_step"]
            eps = group["eps"]
            ns_eps = group["ns_eps"]

            adamw_lr = group["adamw_lr"]
            init_lr = group["_init_lr"]
            init_adamw_lr = group["_init_adamw_lr"]
            if init_lr > 0.0 and adamw_lr == init_adamw_lr and lr != init_lr:
                adamw_lr = lr * (init_adamw_lr / init_lr)
            b1, b2 = group["adamw_betas"]
            adamw_wd = group["adamw_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    rows, cols = p.shape
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["row_sq_ema"] = torch.zeros(rows, dtype=torch.float32, device=p.device)
                        state["col_sq_ema"] = torch.zeros(cols, dtype=torch.float32, device=p.device)

                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    r_ema = state["row_sq_ema"]
                    c_ema = state["col_sq_ema"]

                    m.mul_(mu).add_(g, alpha=1.0 - mu)
                    bc1 = 1.0 - mu ** t
                    m_hat = m / bc1
                    g_nesterov = m_hat * mu + g * (1.0 - mu)

                    g_sq = g.float().square()
                    r_ema.mul_(beta2_eq).add_(g_sq.mean(dim=1), alpha=1.0 - beta2_eq)
                    c_ema.mul_(beta2_eq).add_(g_sq.mean(dim=0), alpha=1.0 - beta2_eq)

                    r_rel = (r_ema / r_ema.mean().clamp_min(eps)).clamp_min(1e-6)
                    c_rel = (c_ema / c_ema.mean().clamp_min(eps)).clamp_min(1e-6)
                    inv_r = r_rel.pow(-eq_power).clamp(eq_lo, eq_hi)
                    inv_c = c_rel.pow(-eq_power).clamp(eq_lo, eq_hi)
                    g_eq = g_nesterov.float() * inv_r.unsqueeze(1) * inv_c.unsqueeze(0)

                    u = _polar_express_5(g_eq.to(dtype=g.dtype), eps=ns_eps)

                    bc2 = 1.0 - beta2_eq ** t
                    r_hat_sqrt = (r_ema / bc2).sqrt().clamp_min(eps)
                    m_row_rms = m_hat.float().square().mean(dim=1).sqrt()
                    row_snr = (m_row_rms / r_hat_sqrt).clamp(tr_min, tr_max)

                    aspect = math.sqrt(max(rows, cols) / min(rows, cols))
                    u_gated = u.float() * row_snr.unsqueeze(1)
                    scale = lr * aspect

                    if max_rel_step > 0.0:
                        p_norm = p.float().norm().clamp_min(1e-3)
                        u_norm = u_gated.norm().clamp_min(ns_eps)
                        rel_ratio = (scale * u_norm) / p_norm
                        cap = (max_rel_step / rel_ratio.clamp_min(1e-12)).clamp_max(1.0)
                        scale = scale * cap

                    u_p = u_gated.to(dtype=p.dtype)
                    if wd > 0.0:
                        mask = ((u_p * p) >= 0).to(dtype=p.dtype)
                        p.addcmul_(p, mask, value=-lr * wd)
                    u_p.mul_(scale.to(dtype=p.dtype) if torch.is_tensor(scale) else scale)
                    p.add_(u_p, alpha=-1.0)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]

                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    step_size = adamw_lr / bc1
                    denom = (v / bc2).sqrt().add_(eps)

                    if adamw_wd > 0.0:
                        p.mul_(1.0 - adamw_lr * adamw_wd)
                    p.addcdiv_(m, denom, value=-step_size)

        return loss


def build_optimizer(model: torch.nn.Module) -> PolarTrustEQ:
    params = [p for p in model.parameters() if p.requires_grad]
    return PolarTrustEQ(
        params,
        lr=0.02,
        momentum=0.95,
        beta2_eq=0.98,
        eq_power=0.25,
        eq_clamp=(0.5, 2.0),
        weight_decay=0.015,
        tr_min=0.65,
        tr_max=1.15,
        max_rel_step=0.25,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd=0.01,
        eps=1e-8,
        ns_eps=1e-7,
    )
