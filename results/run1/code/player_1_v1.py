import torch
from torch.optim import Optimizer


def _newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz polar approximation using standard tensor ops."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-2, -1)
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class KFMuon(Optimizer):
    """Kronecker-Factored Spectral-Curvature Optimizer (KF-Muon)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        beta2: float = 0.95,
        alpha: float = 0.25,
        clamp_min: float = 0.05,
        clamp_max: float = 20.0,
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
                    raise RuntimeError("KFMuon does not support sparse gradients")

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

                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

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

                    r_rel = r_hat / (r_hat.mean() + eps)
                    c_rel = c_hat / (c_hat.mean() + eps)
                    inv_r = r_rel.clamp(min=clamp_min, max=clamp_max).pow(-alpha).to(dtype=u.dtype)
                    inv_c = c_rel.clamp(min=clamp_min, max=clamp_max).pow(-alpha).to(dtype=u.dtype)

                    u_pre = u * inv_r * inv_c
                    o = _newton_schulz_5(u_pre)
                    d = o * inv_r * inv_c

                    o_norm = o.norm()
                    d_norm = d.norm()
                    if d_norm > 0:
                        d = d * (o_norm / (d_norm + eps))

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
    params = [p for p in model.parameters() if p.requires_grad]
    return KFMuon(
        params,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        beta2=0.95,
        alpha=0.25,
        clamp_min=0.05,
        clamp_max=20.0,
        weight_decay=0.01,
        eps=1e-8,
        adamw_lr=3e-3,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
    )
