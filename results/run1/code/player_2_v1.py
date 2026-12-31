import torch
from torch.optim import Optimizer


def _newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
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


class CMuonMT(Optimizer):
    """Cautious Multi-Timescale Orthogonalized Momentum (CMuon-MT)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        beta_fast: float = 0.92,
        beta_slow: float = 0.99,
        slow_mix: float = 0.25,
        slow_warmup_steps: int = 160,
        nesterov_alpha: float = 0.85,
        cautious_floor: float = 0.25,
        trust_strength: float = 0.25,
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
            trust_strength=trust_strength,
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
            adamw_lr = group["adamw_lr"] if group["adamw_lr"] is not None else lr
            beta_fast = group["beta_fast"]
            beta_slow = group["beta_slow"]
            slow_mix_max = group["slow_mix"]
            slow_warmup = max(1, group["slow_warmup_steps"])
            nest_alpha = group["nesterov_alpha"]
            cautious_floor = group["cautious_floor"]
            trust_strength = group["trust_strength"]
            ns_steps = group["ns_steps"]
            beta_v = group["adamw_beta_v"]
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
                    if not is_matrix:
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                t = state["step"]

                g_f32 = grad.float()
                m_fast = state["m_fast"]
                m_slow = state["m_slow"]

                m_fast.mul_(beta_fast).add_(g_f32, alpha=1.0 - beta_fast)
                m_slow.mul_(beta_slow).add_(g_f32, alpha=1.0 - beta_slow)

                m_fast_hat = m_fast / (1.0 - beta_fast ** t)
                m_slow_hat = m_slow / (1.0 - beta_slow ** t)

                slow_w = slow_mix_max * min(1.0, t / slow_warmup)

                if is_matrix:
                    u_fast = g_f32 * (1.0 - nest_alpha) + m_fast_hat * nest_alpha
                    u = u_fast * (1.0 - slow_w) + m_slow_hat * slow_w

                    u_ns = u.to(p.dtype) if p.dtype in (torch.bfloat16, torch.float32) else u
                    orth = _newton_schulz_orthogonalize(u_ns, steps=ns_steps).float()

                    agree = (orth * g_f32 > 0).float()
                    gate = agree.mul_(1.0 - cautious_floor).add_(cautious_floor)
                    orth.mul_(gate).div_(gate.mean().clamp_min(1e-6))

                    g_norm = g_f32.norm()
                    s_norm = m_slow_hat.norm()
                    cos_sim = ((g_f32 * m_slow_hat).sum() / (g_norm * s_norm + 1e-12)).clamp(-1.0, 1.0)
                    trust = (1.0 - trust_strength) + trust_strength * cos_sim

                    scale = (max(1.0, p.size(0) / p.size(1)) ** 0.5)
                    orth.mul_(trust)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-(lr * scale))
                else:
                    v = state["v"]
                    v.mul_(beta_v).add_(g_f32 * g_f32, alpha=1.0 - beta_v)
                    denom = (v / (1.0 - beta_v ** t)).sqrt_().add_(eps)

                    m_comb = m_fast_hat * (1.0 - slow_w) + m_slow_hat * slow_w
                    upd = m_comb / denom

                    agree = (upd * g_f32 > 0).float()
                    gate = agree.mul_(1.0 - cautious_floor).add_(cautious_floor)
                    upd.mul_(gate).div_(gate.mean().clamp_min(1e-6))

                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return CMuonMT(
        params,
        lr=0.02,
        adamw_lr=3e-3,
        beta_fast=0.92,
        beta_slow=0.99,
        slow_mix=0.25,
        slow_warmup_steps=160,
        nesterov_alpha=0.85,
        cautious_floor=0.25,
        trust_strength=0.25,
        ns_steps=5,
        adamw_beta_v=0.999,
        weight_decay=0.01,
        eps=1e-8,
        min_matrix_dim=8,
    )
