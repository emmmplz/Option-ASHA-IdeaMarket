import math
import torch
from torch.optim import Optimizer


_NS5_SCHEDULE = (
    (8.156554507637, -22.4832929255779, 15.8787699152074),
    (4.0429299351667, -2.8089174659087, 0.5000178451051),
    (3.8916678022926, -2.7724841532176, 0.5060648178503),
    (3.2857536577556, -2.3681294933425, 0.4644902423300),
    (2.3465413258596, -1.7097828382687, 0.4232355116930),
)


def _polar_proj_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Non-stationary 5-step quintic polar projection with >=1.02 Frobenius margin."""
    work_dtype = torch.bfloat16 if G.dtype == torch.bfloat16 else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.float().norm().clamp_min(eps) * 1.02
    X = (X.float() / norm).to(dtype=work_dtype)
    for a, b, c in _NS5_SCHEDULE:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class CurvaPolarPB(Optimizer):
    """Symmetric Metric-Pullback CurvaPolar: D^{-1/2} Polar(D^{-1/2} M_nest)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta_h: float = 0.97,
        damping: float = 0.5,
        metric_power: float = 0.5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd: float = 0.01,
        eps: float = 1e-8,
        ns_eps: float = 1e-7,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta_h=beta_h,
            damping=damping,
            metric_power=metric_power,
            weight_decay=weight_decay,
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
            beta_h = group["beta_h"]
            damping = group["damping"]
            metric_power = group["metric_power"]
            wd = group["weight_decay"]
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
                        state["curv_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    h = state["curv_sq"]

                    g_f = g.float()
                    m_prev_f = m.float()

                    dg = g_f - m_prev_f
                    m.mul_(mu).add_(g, alpha=1.0 - mu)
                    h.mul_(beta_h).addcmul_(dg, dg, value=1.0 - beta_h)

                    bc1 = 1.0 - mu ** t
                    m_nest = m.float() * (mu / bc1) + g_f * (1.0 - mu)

                    bc_h = 1.0 - beta_h ** t
                    h_sqrt = (h / bc_h).sqrt()
                    h_ref = h_sqrt.mean().clamp_min(eps)
                    d_inv_sqrt = (h_sqrt + damping * h_ref).pow(-metric_power)
                    d_rms = d_inv_sqrt.square().mean().sqrt().clamp_min(eps)
                    d_inv_sqrt = d_inv_sqrt / d_rms

                    g_inner = d_inv_sqrt * m_nest
                    u = _polar_proj_5(g_inner, eps=ns_eps)
                    u_pull = (d_inv_sqrt * u.float()).to(dtype=p.dtype)

                    rows, cols = p.shape
                    aspect = math.sqrt(max(rows, cols) / min(rows, cols))

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u_pull, alpha=-lr * aspect)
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


def build_optimizer(model: torch.nn.Module) -> CurvaPolarPB:
    params = [p for p in model.parameters() if p.requires_grad]
    return CurvaPolarPB(
        params,
        lr=0.02,
        momentum=0.95,
        beta_h=0.97,
        damping=0.5,
        metric_power=0.5,
        weight_decay=0.01,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd=0.01,
        eps=1e-8,
        ns_eps=1e-7,
    )
