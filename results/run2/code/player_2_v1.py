import torch
from torch.optim import Optimizer


def _newton_schulz_polar(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the polar factor UV^T."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)

    norm = X.float().norm().clamp_min(1e-7)
    X = X.div(norm.to(X.dtype))

    for _ in range(steps):
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)
    return X


class PolarLAMB(Optimizer):
    """Layerwise Trust-Ratio Polar Descent with Stateless Channel Normalization."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        chan_alpha: float = 0.25,
        trust_power: float = 0.5,
        trust_min: float = 0.5,
        trust_max: float = 2.0,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_betas=(0.9, 0.999),
        eps: float = 1e-8,
        min_matrix_dim: int = 8,
    ):
        defaults = dict(
            lr=lr,
            initial_lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            chan_alpha=chan_alpha,
            trust_power=trust_power,
            trust_min=trust_min,
            trust_max=trust_max,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adamw_betas=adamw_betas,
            eps=eps,
            min_matrix_dim=min_matrix_dim,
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
            initial_lr = group["initial_lr"]
            lr_scale = lr / initial_lr if initial_lr > 0.0 else 1.0
            adamw_lr = (
                group["adamw_lr"] * lr_scale
                if group["adamw_lr"] is not None
                else lr
            )

            mu = group["momentum"]
            chan_alpha = group["chan_alpha"]
            trust_power = group["trust_power"]
            trust_min = group["trust_min"]
            trust_max = group["trust_max"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            b1, b2 = group["adamw_betas"]
            eps = group["eps"]
            min_dim = group["min_matrix_dim"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                is_matrix = (p.ndim == 2) and (min(p.shape) >= min_dim)
                state = self.state[p]

                if is_matrix:
                    if len(state) == 0:
                        state["buf"] = torch.zeros_like(p, dtype=torch.float32)
                        state["init_norm"] = p.float().norm().clamp_min(1e-6)

                    buf = state["buf"]
                    g = grad.float()

                    if chan_alpha > 0.0:
                        row_rms = g.pow(2).mean(dim=1, keepdim=True).sqrt_().clamp_min(eps)
                        mean_rms = row_rms.mean().clamp_min(eps)
                        g = g.div((row_rms / mean_rms).pow(chan_alpha))

                    buf.mul_(mu).add_(g)
                    u = g.add(buf, alpha=mu)

                    u_ns = u.to(p.dtype) if p.dtype in (torch.bfloat16, torch.float32) else u
                    orth = _newton_schulz_polar(u_ns, steps=ns_steps)

                    w_norm = p.float().norm().clamp_min(1e-6)
                    trust = (w_norm / state["init_norm"]).clamp(trust_min, trust_max).pow(trust_power)

                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    step_upd = orth.float().mul_(trust).to(p.dtype)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(step_upd, alpha=-(lr * scale))
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    g = grad.float()
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]

                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).add_(g * g, alpha=1.0 - b2)

                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    upd = m_hat / (v_hat.sqrt_().add_(eps))

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    """Build PolarLAMB optimizer respecting external `group['lr']` schedules."""
    params = [p for p in model.parameters() if p.requires_grad]
    return PolarLAMB(
        params,
        lr=0.02,
        adamw_lr=3e-3,
        momentum=0.95,
        chan_alpha=0.25,
        trust_power=0.5,
        trust_min=0.5,
        trust_max=2.0,
        ns_steps=5,
        weight_decay=0.01,
        adamw_betas=(0.9, 0.999),
        eps=1e-8,
        min_matrix_dim=8,
    )
