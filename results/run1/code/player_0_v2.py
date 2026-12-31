import math
import torch
from torch.optim import Optimizer


# Non-stationary 5-step Polar quintic schedule (a_k, b_k, c_k).
# Using the exact same 5 iterations (3 matmuls/iter) as Muon, this maps
# singular values in [0.01, 1/1.03] tightly around 1.0 with lower overshoot.
_POLAR5_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


class EQMuon(Optimizer):
    """Symmetric-Pullback Equilibrated Polar-5 Muon optimizer (v2).

    Improvements over v1:
    1. Symmetric dual-metric pullback D_r @ polar(D_r @ U @ D_c) @ D_c
       guarantees <U, update> = ||D_r @ U @ D_c||_* > 0 (strict descent)
       for any momentum matrix U and positive diagonal scalings D_r, D_c.
    2. 3% Frobenius safety margin (1.03 * ||X||_F) prevents bf16 overshoot
       during the high-slope early quintic iterations.
    3. Algebraic cancellation of bias correction in mean-normalized row/col
       second moments, rsqrt-based inverse-fourth-root scaling, amortized
       variance updates (every 4 steps after warmup), and native bf16
       Newton-Schulz matmuls eliminate redundant float32 casts/allocations
       for XPU wall-clock efficiency.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eq_tau: float = 5e-2,
        eq_refresh: int = 4,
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
            eq_tau=eq_tau,
            eq_refresh=eq_refresh,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _polar5_orthogonalize(u: torch.Tensor) -> torch.Tensor:
        transposed = u.size(0) > u.size(1)
        x = u.transpose(-2, -1) if transposed else u
        x = x.to(torch.bfloat16)
        # 1.03 safety factor keeps spectral norm strictly < 1 under bf16 rounding
        x = x / (x.norm() * 1.03 + 1e-7)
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
            eq_tau = group["eq_tau"]
            eq_refresh = group["eq_refresh"]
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
                    # --- Symmetric EQ-Muon path for 2D weight matrices ---
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(g)
                        state["row_sq"] = torch.zeros(
                            (p.size(0), 1), device=p.device, dtype=p.dtype
                        )
                        state["col_sq"] = torch.zeros(
                            (1, p.size(1)), device=p.device, dtype=p.dtype
                        )
                        state["d_r"] = torch.ones(
                            (p.size(0), 1), device=p.device, dtype=p.dtype
                        )
                        state["d_c"] = torch.ones(
                            (1, p.size(1)), device=p.device, dtype=p.dtype
                        )

                    state["step"] += 1
                    t = state["step"]
                    buf = state["momentum_buffer"]

                    # Nesterov momentum in native dtype (no fp32 cast)
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

                    # Amortized rank-1 variance tracking; bc2 cancels in mean-normalization
                    if t <= 10 or (t % eq_refresh) == 0:
                        row_sq = state["row_sq"]
                        col_sq = state["col_sq"]
                        g_sq = g * g
                        one_m_b2 = 1.0 - beta2
                        row_sq.mul_(beta2).add_(g_sq.mean(dim=1, keepdim=True), alpha=one_m_b2)
                        col_sq.mul_(beta2).add_(g_sq.mean(dim=0, keepdim=True), alpha=one_m_b2)

                        r_norm = row_sq / (row_sq.mean() + 1e-6)
                        c_norm = col_sq / (col_sq.mean() + 1e-6)
                        # Damped inverse-fourth-root via fast chained sqrt/rsqrt (no pow)
                        # Applied symmetrically -> total effective exponent = -0.5
                        state["d_r"] = (r_norm + eq_tau).sqrt().rsqrt()
                        state["d_c"] = (c_norm + eq_tau).sqrt().rsqrt()

                    d_r = state["d_r"]
                    d_c = state["d_c"]

                    # Inner congruence scaling: D_r @ U @ D_c
                    u_eq = (u * d_r) * d_c
                    # 5-step Polar quintic in bf16 for XPU XMX throughput
                    orth = self._polar5_orthogonalize(u_eq).to(p.dtype)
                    # Outer dual-metric pullback: D_r @ polar(D_r @ U @ D_c) @ D_c
                    # Guarantees <U, update> = ||D_r @ U @ D_c||_* > 0
                    update = (orth * d_r) * d_c

                    aspect_scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * aspect_scale)
                else:
                    # --- Decoupled AdamW path for 1D / small parameters ---
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                    exp_avg_sq.mul_(b2).add_(g * g, alpha=1.0 - b2)

                    bc1 = 1.0 - (b1 ** t)
                    bc2 = 1.0 - (b2 ** t)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = adamw_lr / bc1

                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_(exp_avg / denom, alpha=-step_size)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return EQMuon(
        params,
        lr=0.02,
        adamw_lr=3e-3,
        momentum=0.95,
        beta2=0.95,
        eq_tau=5e-2,
        eq_refresh=4,
        adamw_betas=(0.9, 0.999),
        adamw_eps=1e-8,
        weight_decay=0.01,
        nesterov=True,
    )
