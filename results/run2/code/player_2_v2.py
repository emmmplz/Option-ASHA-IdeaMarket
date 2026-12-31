import torch
from torch.optim import Optimizer


_NS_COEFFS_5 = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _newton_schulz_polar_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Non-stationary 5-step quintic Newton-Schulz iteration approximating UV^T."""
    X = G
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)

    norm = X.float().norm().clamp_min(1e-7)
    X = X.div(norm.to(X.dtype))

    for a, b, c in _NS_COEFFS_5[:steps]:
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)
    return X


class DualPolar(Optimizer):
    """Dual-Preconditioned Non-Stationary Polar Descent (DualPolar)."""

    def __init__(
        self,
        params,
        lr: float = 0.018,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta_v: float = 0.99,
        precond_power: float = 0.25,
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
            beta_v=beta_v,
            precond_power=precond_power,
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
            beta_v = group["beta_v"]
            precond_power = group["precond_power"]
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
                    m_dim, n_dim = p.size(0), p.size(1)
                    if len(state) == 0:
                        state["step"] = 0
                        state["buf"] = torch.zeros_like(p, dtype=torch.float32)
                        state["r"] = torch.zeros(m_dim, device=p.device, dtype=torch.float32)
                        state["c"] = torch.zeros(n_dim, device=p.device, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    g = grad.float()

                    buf = state["buf"]
                    buf.mul_(mu).add_(g)
                    u = g.add(buf, alpha=mu)

                    g_sq = g * g
                    r = state["r"]
                    c = state["c"]
                    r.mul_(beta_v).add_(g_sq.mean(dim=1), alpha=1.0 - beta_v)
                    c.mul_(beta_v).add_(g_sq.mean(dim=0), alpha=1.0 - beta_v)

                    bc_v = 1.0 - beta_v ** t
                    r_hat = r / bc_v
                    c_hat = c / bc_v
                    r_mean = r_hat.mean().clamp_min(eps)
                    scale_rc = (r_hat.unsqueeze(1) * c_hat.unsqueeze(0) / r_mean).clamp_min(eps)
                    if precond_power == 0.25:
                        precond = scale_rc.sqrt().sqrt()
                    else:
                        precond = scale_rc.pow(precond_power)

                    u_pre = u.div(precond)

                    u_ns = u_pre.to(p.dtype) if p.dtype in (torch.bfloat16, torch.float32) else u_pre
                    orth = _newton_schulz_polar_ns(u_ns, steps=ns_steps)

                    target_fnorm = min(m_dim, n_dim) ** 0.5
                    orth_fnorm = orth.float().norm().clamp_min(1e-6)
                    calib = (target_fnorm / orth_fnorm).clamp(0.8, 1.5)
                    aspect = max(1.0, m_dim / n_dim) ** 0.5

                    step_upd = orth.float().mul_(calib).to(p.dtype)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(step_upd, alpha=-(lr * aspect))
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
    params = [p for p in model.parameters() if p.requires_grad]
    return DualPolar(
        params,
        lr=0.018,
        adamw_lr=3e-3,
        momentum=0.95,
        beta_v=0.99,
        precond_power=0.25,
        ns_steps=5,
        weight_decay=0.01,
        adamw_betas=(0.9, 0.999),
        eps=1e-8,
        min_matrix_dim=8,
    )
