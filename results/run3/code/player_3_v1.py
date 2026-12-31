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


def _polar_proj_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    work_dtype = torch.bfloat16 if G.dtype == torch.bfloat16 else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.float().norm().clamp_min(eps) * 1.02
    X = (X.float() / norm).to(dtype=work_dtype)
    for a, b, c in _POLAR_EXPRESS_5:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class PolarBB(Optimizer):
    """Cross-Layer Normalized Barzilai-Borwein Polar Express Optimizer."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta_bb: float = 0.92,
        bb_power: float = 0.35,
        bb_clamp=(0.65, 1.55),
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
            beta_bb=beta_bb,
            bb_power=bb_power,
            bb_clamp=bb_clamp,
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
            beta_bb = group["beta_bb"]
            bb_power = group["bb_power"]
            bb_lo, bb_hi = group["bb_clamp"]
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

            pending_2d = []
            bb_values = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["bb_ema"] = torch.ones((), dtype=torch.float32, device=p.device)
                        state["prev_s_norm"] = torch.zeros((), dtype=torch.float32, device=p.device)
                        state["bb_init"] = False

                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    bb_ema = state["bb_ema"]
                    prev_s_norm = state["prev_s_norm"]

                    g_f = g.float()
                    m_prev_f = m.float()
                    y_norm = (g_f - m_prev_f).norm() * (1.0 - mu)

                    m.mul_(mu).add_(g, alpha=1.0 - mu)
                    bc1 = 1.0 - mu ** t
                    m_nest = m.float() * (mu / bc1) + g_f * (1.0 - mu)

                    if t > 1:
                        alpha_raw = (prev_s_norm / y_norm.clamp_min(eps)).clamp(1e-4, 1e4)
                        if not state["bb_init"]:
                            bb_ema.copy_(alpha_raw)
                            state["bb_init"] = True
                        else:
                            bb_ema.mul_(beta_bb).add_(alpha_raw, alpha=1.0 - beta_bb)

                    u = _polar_proj_5(m_nest, eps=ns_eps)
                    rows, cols = p.shape
                    aspect = math.sqrt(max(rows, cols) / min(rows, cols))

                    pending_2d.append((p, u, aspect, state))
                    bb_values.append(bb_ema)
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

            if pending_2d:
                bb_ref = torch.stack(bb_values).mean().clamp_min(eps)
                for p, u, aspect, state in pending_2d:
                    ratio = (state["bb_ema"] / bb_ref).clamp_min(1e-6)
                    gamma = ratio.pow(bb_power).clamp(bb_lo, bb_hi)
                    eff_lr = gamma * (lr * aspect)

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    u_p = u.to(dtype=p.dtype)
                    u_p.mul_(eff_lr.to(dtype=p.dtype))
                    p.add_(u_p, alpha=-1.0)

                    state["prev_s_norm"].copy_(eff_lr * u.float().norm())

        return loss


def build_optimizer(model: torch.nn.Module) -> PolarBB:
    params = [p for p in model.parameters() if p.requires_grad]
    return PolarBB(
        params,
        lr=0.02,
        momentum=0.95,
        beta_bb=0.92,
        bb_power=0.35,
        bb_clamp=(0.65, 1.55),
        weight_decay=0.01,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_wd=0.01,
        eps=1e-8,
        ns_eps=1e-7,
    )
