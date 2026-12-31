import torch
from torch.optim import Optimizer


_NS_COEFFS_5 = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _newton_schulz_nonstationary(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Non-stationary 5-step quintic Newton-Schulz iteration approximating UV^T.

    Maps singular values in [0.01, 1.0] into [0.978, 1.019] using only standard
    matrix multiplications and elementwise ops (XPU-safe, zero extra FLOPs).
    """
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


class CMuonNSPlus(Optimizer):
    """Cautious Preconditioned Non-Stationary Muon (CMuon-NS+).

    Key components:
      1. Dual-timescale fp32 momentum (fast Nesterov EMA + warmed-up slow EMA)
         for low-variance updates without sacrificing early responsiveness.
      2. Lightweight factored row/column second-moment preconditioning (O(m+n) state,
         tempered exponent 0.25) applied before orthogonalization to handle
         ill-conditioned row/column gradient scales.
      3. Soft cautious gradient-agreement gating applied BEFORE Newton-Schulz so
         the output retains a clean, undistorted polar-factor singular spectrum.
      4. Sharper non-stationary 5-step quintic Newton-Schulz polynomial schedule.
      5. Single param_group storing primary `lr` and `adamw_lr` so external
         warmup + cosine LR schedulers scale both automatically.
    """

    def __init__(
        self,
        params,
        lr: float = 0.017,
        adamw_lr: float = 3e-3,
        beta_fast: float = 0.92,
        beta_slow: float = 0.99,
        slow_mix: float = 0.25,
        slow_warmup_steps: int = 160,
        nesterov_alpha: float = 0.85,
        cautious_floor: float = 0.35,
        beta_v: float = 0.99,
        ns_steps: int = 5,
        adamw_beta_v: float = 0.999,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        min_matrix_dim: int = 8,
    ):
        defaults = dict(
            lr=lr,
            initial_lr=lr,
            adamw_lr=adamw_lr,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            slow_mix=slow_mix,
            slow_warmup_steps=slow_warmup_steps,
            nesterov_alpha=nesterov_alpha,
            cautious_floor=cautious_floor,
            beta_v=beta_v,
            ns_steps=ns_steps,
            adamw_beta_v=adamw_beta_v,
            weight_decay=weight_decay,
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

            beta_fast = group["beta_fast"]
            beta_slow = group["beta_slow"]
            slow_mix_max = group["slow_mix"]
            slow_warmup = max(1, group["slow_warmup_steps"])
            nest_alpha = group["nesterov_alpha"]
            cautious_floor = group["cautious_floor"]
            beta_v_rc = group["beta_v"]
            ns_steps = group["ns_steps"]
            adamw_beta_v = group["adamw_beta_v"]
            wd = group["weight_decay"]
            eps = group["eps"]
            min_dim = group["min_matrix_dim"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                is_matrix = (p.ndim == 2) and (min(p.shape) >= min_dim)
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["m_fast"] = torch.zeros_like(p, dtype=torch.float32)
                    state["m_slow"] = torch.zeros_like(p, dtype=torch.float32)
                    if is_matrix:
                        state["r"] = torch.zeros(p.size(0), device=p.device, dtype=torch.float32)
                        state["c"] = torch.zeros(p.size(1), device=p.device, dtype=torch.float32)
                    else:
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                t = state["step"]

                g_f32 = grad.float()
                m_fast = state["m_fast"]
                m_slow = state["m_slow"]

                # Dual-timescale EMA updates in fp32
                m_fast.mul_(beta_fast).add_(g_f32, alpha=1.0 - beta_fast)
                m_slow.mul_(beta_slow).add_(g_f32, alpha=1.0 - beta_slow)

                m_fast_hat = m_fast / (1.0 - beta_fast ** t)
                m_slow_hat = m_slow / (1.0 - beta_slow ** t)
                slow_w = slow_mix_max * min(1.0, t / slow_warmup)

                if is_matrix:
                    # Factored row/column second-moment preconditioning (Adafactor-style, O(m+n))
                    g_sq = g_f32 * g_f32
                    r = state["r"]
                    c = state["c"]
                    r.mul_(beta_v_rc).add_(g_sq.mean(dim=1), alpha=1.0 - beta_v_rc)
                    c.mul_(beta_v_rc).add_(g_sq.mean(dim=0), alpha=1.0 - beta_v_rc)

                    bc_v_rc = 1.0 - beta_v_rc ** t
                    r_hat = r / bc_v_rc
                    c_hat = c / bc_v_rc
                    r_mean = r_hat.mean().clamp_min(eps)
                    # Tempered exponent 0.25 avoids over-amplifying tiny rows/cols
                    scale_rc = (r_hat.unsqueeze(1) * c_hat.unsqueeze(0) / r_mean).clamp_min(eps)
                    precond = scale_rc.sqrt().sqrt()

                    # Nesterov fast EMA blended with variance-reduced slow EMA
                    u_fast = g_f32 * (1.0 - nest_alpha) + m_fast_hat * nest_alpha
                    u = u_fast * (1.0 - slow_w) + m_slow_hat * slow_w

                    # Soft cautious gradient-agreement gating BEFORE orthogonalization
                    agree = (u * g_f32 > 0).float()
                    gate = agree.mul_(1.0 - cautious_floor).add_(cautious_floor)
                    u.mul_(gate).div_(precond)

                    # Non-stationary 5-step quintic Newton-Schulz preserves polar-factor spectrum
                    u_ns = u.to(p.dtype) if p.dtype in (torch.bfloat16, torch.float32) else u
                    orth = _newton_schulz_nonstationary(u_ns, steps=ns_steps)

                    # Aspect-ratio scaling matching Muon convention
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-(lr * scale))
                else:
                    # 1D / small / non-matrix params: cautious multi-timescale AdamW
                    v = state["v"]
                    v.mul_(adamw_beta_v).add_(g_f32 * g_f32, alpha=1.0 - adamw_beta_v)
                    denom = (v / (1.0 - adamw_beta_v ** t)).sqrt_().add_(eps)

                    m_comb = m_fast_hat * (1.0 - slow_w) + m_slow_hat * slow_w
                    upd = m_comb / denom

                    agree = (upd * g_f32 > 0).float()
                    gate = agree.mul_(1.0 - cautious_floor).add_(cautious_floor)
                    upd.mul_(gate).div_(gate.mean().clamp_min(1e-6))

                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    """Build CMuon-NS+ optimizer with a unified param_group for external LR scheduling."""
    params = [p for p in model.parameters() if p.requires_grad]
    return CMuonNSPlus(
        params,
        lr=0.017,
        adamw_lr=3e-3,
        beta_fast=0.92,
        beta_slow=0.99,
        slow_mix=0.25,
        slow_warmup_steps=160,
        nesterov_alpha=0.85,
        cautious_floor=0.35,
        beta_v=0.99,
        ns_steps=5,
        adamw_beta_v=0.999,
        weight_decay=0.01,
        eps=1e-8,
        min_matrix_dim=8,
    )
