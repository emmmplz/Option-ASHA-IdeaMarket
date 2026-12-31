import torch
from torch.optim import Optimizer


_POLAR_EXPRESS_5 = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _polar_express_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step non-stationary quintic Newton-Schulz polar projection UV^T."""
    X = G
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)

    norm = X.float().norm().clamp_min(1e-7)
    X = X.div(norm.to(X.dtype))

    for a, b, c in _POLAR_EXPRESS_5[:steps]:
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)
    return X


class PullbackPolarCWD(Optimizer):
    """Symmetric Variance-Pullback Polar Descent with Cautious Weight Decay."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta_v: float = 0.99,
        metric_power: float = 0.20,
        metric_floor: float = 0.10,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_betas=(0.90, 0.999),
        eps: float = 1e-8,
        min_matrix_dim: int = 8,
    ):
        defaults = dict(
            lr=lr,
            initial_lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            beta_v=beta_v,
            metric_power=metric_power,
            metric_floor=metric_floor,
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
            metric_power = group["metric_power"]
            metric_floor = group["metric_floor"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            wb1, wb2 = group["adamw_betas"]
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

                    # 1. Nesterov momentum in raw-gradient Euclidean metric
                    buf = state["buf"]
                    buf.mul_(mu).add_(g)
                    u = g.add(buf, alpha=mu)

                    # 2. Tempered, damped SPD diagonal metrics D_r, D_c
                    g_sq = g * g
                    r = state["r"]
                    c = state["c"]
                    r.mul_(beta_v).add_(g_sq.mean(dim=1), alpha=1.0 - beta_v)
                    c.mul_(beta_v).add_(g_sq.mean(dim=0), alpha=1.0 - beta_v)

                    bc_v = 1.0 - beta_v ** t
                    r_rms = (r / bc_v).clamp_min(eps).sqrt_()
                    c_rms = (c / bc_v).clamp_min(eps).sqrt_()

                    r_mean = r_rms.mean().clamp_min(eps)
                    c_mean = c_rms.mean().clamp_min(eps)

                    r_norm = (r_rms + metric_floor * r_mean) / ((1.0 + metric_floor) * r_mean)
                    c_norm = (c_rms + metric_floor * c_mean) / ((1.0 + metric_floor) * c_mean)

                    d_r_inv = r_norm.clamp_min(eps).pow(-metric_power)
                    d_c_inv = c_norm.clamp_min(eps).pow(-metric_power)

                    # 3. Exact symmetric pullback into Polar-Express (bf16 on XPU for speed)
                    u_scaled = u * d_r_inv.unsqueeze(1) * d_c_inv.unsqueeze(0)
                    ns_dtype = torch.bfloat16 if p.device.type == "xpu" else p.dtype
                    orth_inner = _polar_express_ns(u_scaled.to(ns_dtype), steps=ns_steps).float()

                    # Pull back through the same symmetric metric to guarantee <u, O> > 0
                    orth = orth_inner * d_r_inv.unsqueeze(1) * d_c_inv.unsqueeze(0)

                    aspect = max(1.0, m_dim / n_dim) ** 0.5
                    orth_p = orth.to(p.dtype)

                    # 4. Cautious decoupled weight decay (active where W * O > 0)
                    if wd != 0.0:
                        mask = (orth_p * p > 0).to(p.dtype)
                        p.addcmul_(p, mask, value=-(lr * (2.0 * wd)))

                    p.add_(orth_p, alpha=-(lr * aspect))
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p, dtype=torch.float32)
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    g = grad.float()
                    m = state["m"]
                    v = state["v"]

                    m.mul_(wb1).add_(g, alpha=1.0 - wb1)
                    v.mul_(wb2).add_(g * g, alpha=1.0 - wb2)
                    m_hat = m / (1.0 - wb1 ** t)
                    v_hat = v / (1.0 - wb2 ** t)
                    upd = m_hat / (v_hat.sqrt().add_(eps))

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def build_optimizer(
    model: torch.nn.Module,
    lr: float = 0.02,
    weight_decay: float = 0.01,
) -> Optimizer:
    """Build PullbackPolar-CWD optimizer respecting external `group['lr']` schedules."""
    params = [p for p in model.parameters() if p.requires_grad]
    adamw_lr = 3e-3 * (lr / 0.02) if lr > 0.0 else 3e-3
    return PullbackPolarCWD(
        params,
        lr=lr,
        adamw_lr=adamw_lr,
        momentum=0.95,
        beta_v=0.99,
        metric_power=0.20,
        metric_floor=0.10,
        ns_steps=5,
        weight_decay=weight_decay,
        adamw_betas=(0.90, 0.999),
        eps=1e-8,
        min_matrix_dim=8,
    )
