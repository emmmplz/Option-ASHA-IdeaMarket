import math
import torch
from torch.optim import Optimizer


def _newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if G.dtype == torch.bfloat16 else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.norm().clamp_min(eps)
    X = X / norm
    for _ in range(5):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class PolarTrust(Optimizer):
    """Trust-Region Spectral-RMS Optimizer with Cautious Weight Decay."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2_tr: float = 0.98,
        weight_decay: float = 0.015,
        tr_min: float = 0.6,
        tr_max: float = 1.2,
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
            beta2_tr=beta2_tr,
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
            beta2_tr = group["beta2_tr"]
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
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["grad_sq_ema"] = torch.zeros((), dtype=torch.float32, device=p.device)

                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["grad_sq_ema"]

                    m.mul_(mu).add_(g, alpha=1.0 - mu)
                    bc1 = 1.0 - mu ** t
                    m_hat = m / bc1
                    g_nesterov = m_hat * mu + g * (1.0 - mu)

                    g_norm_sq = g.float().norm().square()
                    v.mul_(beta2_tr).add_(g_norm_sq, alpha=1.0 - beta2_tr)
                    bc2 = 1.0 - beta2_tr ** t
                    v_hat_sqrt = (v / bc2).sqrt().clamp_min(eps)
                    m_norm = m_hat.float().norm()
                    snr_gate = (m_norm / v_hat_sqrt).clamp(tr_min, tr_max)

                    u = _newton_schulz_5(g_nesterov, eps=ns_eps)

                    rows, cols = p.shape
                    aspect = math.sqrt(max(rows, cols) / min(rows, cols))
                    scale = (lr * aspect) * snr_gate

                    if max_rel_step > 0.0:
                        p_norm = p.float().norm().clamp_min(1e-3)
                        u_norm = u.float().norm().clamp_min(ns_eps)
                        rel_ratio = (scale * u_norm) / p_norm
                        cap = (max_rel_step / rel_ratio.clamp_min(1e-12)).clamp_max(1.0)
                        scale = scale * cap

                    u_p = u.to(dtype=p.dtype)
                    if wd > 0.0:
                        mask = ((u_p * p) >= 0).to(dtype=p.dtype)
                        p.addcmul_(p, mask, value=-lr * wd)
                    u_p.mul_(scale.to(dtype=p.dtype))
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


def build_optimizer(model: torch.nn.Module) -> PolarTrust:
    params = [p for p in model.parameters() if p.requires_grad]
    return PolarTrust(
        params,
        lr=0.02,
        momentum=0.95,
        beta2_tr=0.98,
        weight_decay=0.015,
        tr_min=0.6,
        tr_max=1.2,
        max_rel_step=0.25,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd=0.01,
        eps=1e-8,
        ns_eps=1e-7,
    )
