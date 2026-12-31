import math
import torch
from torch.optim import Optimizer


_POLAR5_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


class EQMuon(Optimizer):
    """Factored-Equilibrated Polar-5 Muon optimizer."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eq_gamma: float = 0.35,
        eq_tau: float = 1e-2,
        adamw_betas=(0.9, 0.999),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.01,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            beta2=beta2,
            eq_gamma=eq_gamma,
            eq_tau=eq_tau,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _polar5_orthogonalize(u: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        transposed = u.size(0) > u.size(1)
        x = u.transpose(-2, -1) if transposed else u
        x = x.to(target_dtype)
        x = x / (x.norm() * 1.01 + 1e-7)
        for a, b, c in _POLAR5_COEFFS:
            a_mat = x @ x.transpose(-2, -1)
            b_mat = b * a_mat + c * (a_mat @ a_mat)
            x = a * x + b_mat @ x
        if transposed:
            x = x.transpose(-2, -1)
        return x

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            adamw_lr = group["adamw_lr"]
            momentum = group["momentum"]
            beta2 = group["beta2"]
            eq_gamma = group["eq_gamma"]
            eq_tau = group["eq_tau"]
            b1, b2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if p.ndim == 2 and min(p.shape) >= 8:
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(g)
                        state["row_sq"] = torch.zeros(
                            (p.size(0), 1), device=p.device, dtype=torch.float32
                        )
                        state["col_sq"] = torch.zeros(
                            (1, p.size(1)), device=p.device, dtype=torch.float32
                        )

                    state["step"] += 1
                    t = state["step"]
                    buf = state["momentum_buffer"]
                    row_sq = state["row_sq"]
                    col_sq = state["col_sq"]

                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        u = g.add(buf, alpha=momentum)
                    else:
                        u = buf

                    g_f = g.float()
                    g_sq = g_f * g_f
                    row_sq.mul_(beta2).add_(g_sq.mean(dim=1, keepdim=True), alpha=1.0 - beta2)
                    col_sq.mul_(beta2).add_(g_sq.mean(dim=0, keepdim=True), alpha=1.0 - beta2)

                    bc2 = 1.0 - (beta2 ** t)
                    r_hat = row_sq / bc2
                    c_hat = col_sq / bc2
                    r_norm = r_hat / (r_hat.mean() + 1e-12)
                    c_norm = c_hat / (c_hat.mean() + 1e-12)
                    d_r = (r_norm + eq_tau).pow(-eq_gamma)
                    d_c = (c_norm + eq_tau).pow(-eq_gamma)

                    u_eq = u.float() * d_r * d_c
                    update = self._polar5_orthogonalize(u_eq, p.dtype)

                    aspect_scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * aspect_scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    g_f = g.float()
                    exp_avg.mul_(b1).add_(g_f, alpha=1.0 - b1)
                    exp_avg_sq.mul_(b2).add_(g_f * g_f, alpha=1.0 - b2)

                    bc1 = 1.0 - (b1 ** t)
                    bc2 = 1.0 - (b2 ** t)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = adamw_lr / bc1

                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return EQMuon(
        params,
        lr=0.02,
        adamw_lr=3e-3,
        momentum=0.95,
        beta2=0.95,
        eq_gamma=0.35,
        eq_tau=1e-2,
        adamw_betas=(0.9, 0.999),
        adamw_eps=1e-8,
        weight_decay=0.01,
        nesterov=True,
    )
