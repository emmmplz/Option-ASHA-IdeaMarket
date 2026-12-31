import math
import torch
from torch.optim import Optimizer

_POLAR_COEFFS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _polar_ns5(X: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm() * 1.01 + eps)
    for a, b, c in _POLAR_COEFFS_5:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class ChronoPolar(Optimizer):
    """ChronoPolar: Dual-Timescale Cosine-Gated Momentum + Polar Express."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        beta_fast: float = 0.80,
        beta_slow: float = 0.97,
        w_min: float = 0.35,
        w_span: float = 0.35,
        weight_decay: float = 0.01,
        adamw_betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        use_polar: bool = True,
    ):
        defaults = dict(
            lr=lr,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            w_min=w_min,
            w_span=w_span,
            weight_decay=weight_decay,
            adamw_betas=adamw_betas,
            eps=eps,
            use_polar=use_polar,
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
            wd = group["weight_decay"]
            eps = group["eps"]
            use_polar = group["use_polar"]

            if use_polar:
                bf = group["beta_fast"]
                bs = group["beta_slow"]
                one_minus_bf = 1.0 - bf
                one_minus_bs = 1.0 - bs
                w_min = group["w_min"]
                w_span = group["w_span"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim != 2 or min(p.shape) < 8:
                        self._adamw_step(p, group)
                        continue

                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["m_f"] = g.clone()
                        state["m_s"] = g.clone()
                        u = g
                    else:
                        m_f = state["m_f"]
                        m_s = state["m_s"]

                        m_f.mul_(bf).add_(g, alpha=one_minus_bf)
                        m_s.mul_(bs).add_(g, alpha=one_minus_bs)

                        m_f_hat = m_f / (m_f.norm() + eps)
                        m_s_hat = m_s / (m_s.norm() + eps)
                        cos_sim = (m_f_hat * m_s_hat).sum().clamp(0.0, 1.0)
                        w_fast = w_min + w_span * (1.0 - cos_sim)
                        u = w_fast * m_f_hat + (1.0 - w_fast) * m_s_hat

                    o_t = _polar_ns5(u, eps=1e-7)

                    m_dim, n_dim = p.shape
                    scale = math.sqrt(max(1.0, float(m_dim) / float(n_dim)))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o_t.to(p.dtype), alpha=-lr * scale)
            else:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    self._adamw_step(p, group)

        return loss

    @torch.no_grad()
    def _adamw_step(self, p: torch.Tensor, group: dict):
        lr = group["lr"]
        beta1, beta2 = group["adamw_betas"]
        wd = group["weight_decay"]
        eps = group["eps"]

        g = p.grad.float()
        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(g)
            state["exp_avg_sq"] = torch.zeros_like(g)

        state["step"] += 1
        t = state["step"]
        m = state["exp_avg"]
        v = state["exp_avg_sq"]

        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).add_(g * g, alpha=1.0 - beta2)

        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t
        denom = (v / bc2).sqrt().add_(eps)
        step_dir = (m / bc1) / denom

        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        p.add_(step_dir.to(p.dtype), alpha=-lr)


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    polar_params = []
    other_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 8:
            polar_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if polar_params:
        param_groups.append({"params": polar_params, "lr": 0.02, "use_polar": True})
    if other_params:
        param_groups.append({"params": other_params, "lr": 3e-3, "use_polar": False})
    return ChronoPolar(param_groups)
