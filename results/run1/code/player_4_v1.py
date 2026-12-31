import math
import torch
from torch.optim import Optimizer


def _newton_schulz_polar(X: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.norm()
    X = X / (norm + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class PrismMD(Optimizer):
    """Polarized RMS-Preconditioned Sign Mirror Descent (PrismMD)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta2: float = 0.98,
        sign_mix: float = 0.25,
        sign_gamma: float = 1.5,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        use_spectral: bool = True,
    ):
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            _init_adamw_lr=adamw_lr,
            momentum=momentum,
            beta2=beta2,
            sign_mix=sign_mix,
            sign_gamma=sign_gamma,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adamw_betas=adamw_betas,
            eps=eps,
            use_spectral=use_spectral,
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
            use_spectral = group["use_spectral"]

            if use_spectral:
                mu = group["momentum"]
                beta2 = group["beta2"]
                sign_mix = group["sign_mix"]
                sign_gamma = group["sign_gamma"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim != 2 or min(p.shape) < 8:
                        self._adamw_update(p, group)
                        continue

                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["buf"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)

                    state["step"] += 1
                    t = state["step"]
                    buf = state["buf"]
                    v = state["v"]

                    buf.mul_(mu).add_(g)
                    m_nesterov = g + mu * buf

                    v.mul_(beta2).add_(g * g, alpha=1.0 - beta2)
                    bc2 = 1.0 - beta2 ** t
                    v_hat = v / bc2
                    precond = (v_hat + eps).sqrt().sqrt()
                    m_hat = m_nesterov / precond

                    o_t = _newton_schulz_polar(m_hat, steps=ns_steps, eps=1e-7)
                    o_norm = o_t.norm()

                    if sign_mix > 0.0:
                        rms_m = (m_hat * m_hat).mean().sqrt()
                        s_t = torch.tanh(sign_gamma * (m_hat / (rms_m + eps)))
                        s_norm = s_t.norm()
                        s_t = s_t * (o_norm / (s_norm + eps))
                        d_t = (1.0 - sign_mix) * o_t + sign_mix * s_t
                        d_norm = d_t.norm()
                        d_t = d_t * (o_norm / (d_norm + eps))
                    else:
                        d_t = o_t

                    m, n = p.shape
                    scale = math.sqrt(max(1.0, float(m) / float(n)))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(d_t.to(p.dtype), alpha=-lr * scale)
            else:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    self._adamw_update(p, group)

        return loss

    @torch.no_grad()
    def _adamw_update(self, p: torch.Tensor, group: dict):
        adamw_lr = group["adamw_lr"]
        if not group["use_spectral"] and adamw_lr == group["_init_adamw_lr"]:
            adamw_lr = group["lr"]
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
            p.mul_(1.0 - adamw_lr * wd)
        p.add_(step_dir.to(p.dtype), alpha=-adamw_lr)


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    spectral_params = []
    other_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 8:
            spectral_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if spectral_params:
        param_groups.append(
            {
                "params": spectral_params,
                "lr": 0.02,
                "adamw_lr": 3e-3,
                "use_spectral": True,
            }
        )
    if other_params:
        param_groups.append(
            {
                "params": other_params,
                "lr": 3e-3,
                "adamw_lr": 3e-3,
                "use_spectral": False,
            }
        )
    return PrismMD(param_groups)
