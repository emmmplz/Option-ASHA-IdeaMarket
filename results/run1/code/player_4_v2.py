import math
import torch
from torch.optim import Optimizer

# Non-stationary 5-step Polar Express quintic coefficients (Amsel et al. 2025)
# Maps singular values in [0.01, 1.0] tightly to [0.86, 1.14] with peak < 2.0.
_POLAR_EXPRESS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _polar_express_5(X: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute approximate polar factor via non-stationary 5-step quintic iterations."""
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.norm()
    X = X / (norm * 1.01 + eps)
    for a, b, c in _POLAR_EXPRESS_5:
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class PrismMDv2(Optimizer):
    """PrismMD v2: Exact Polar-Express Retraction with Outer RMS Calibration
    and Annealed Sign Mirror-Descent Blending.

    Changes from v1:
      1. Moves diagonal RMS scaling *outside* the polar retraction so the
         Newton-Schulz step operates on raw Nesterov momentum, preserving
         rotational invariance and the exact descent property.
      2. Replaces stationary Muon quintic coefficients with a tighter
         non-stationary 5-step Polar Express schedule that sharply maps
         singular values in [0.01, 1.0] into [0.86, 1.14].
      3. Lowers and exponentially anneals the smooth tanh sign mirror blend
         from 0.15 down to 0.04 (tau=400 steps) to preserve early accuracy
         while sharpening late cross-entropy calibration.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        adamw_lr: float = 3e-3,
        momentum: float = 0.95,
        beta2: float = 0.98,
        rms_damp: float = 0.20,
        sign_mix_init: float = 0.15,
        sign_mix_min: float = 0.04,
        sign_tau: float = 400.0,
        sign_gamma: float = 1.25,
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
            rms_damp=rms_damp,
            sign_mix_init=sign_mix_init,
            sign_mix_min=sign_mix_min,
            sign_tau=sign_tau,
            sign_gamma=sign_gamma,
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
                rms_damp = group["rms_damp"]
                sign_mix_init = group["sign_mix_init"]
                sign_mix_min = group["sign_mix_min"]
                sign_tau = group["sign_tau"]
                sign_gamma = group["sign_gamma"]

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

                    # 1. Raw Nesterov momentum (preserves rotational invariance)
                    buf.mul_(mu).add_(g)
                    m_nesterov = g + mu * buf

                    # 2. Tighter non-stationary 5-step Polar Express retraction
                    o_t = _polar_express_5(m_nesterov, eps=1e-7)
                    o_norm = o_t.norm()

                    # 3. Annealed smooth sign mirror blend (0.15 -> 0.04)
                    sign_mix = sign_mix_min + (sign_mix_init - sign_mix_min) * math.exp(-float(t) / sign_tau)
                    if sign_mix > 0.0:
                        rms_m = (m_nesterov * m_nesterov).mean().sqrt()
                        s_t = torch.tanh(sign_gamma * (m_nesterov / (rms_m + eps)))
                        s_t = s_t * (o_norm / (s_t.norm() + eps))
                        d_t = (1.0 - sign_mix) * o_t + sign_mix * s_t
                    else:
                        d_t = o_t

                    # 4. Outer (post-polar) gentle diagonal RMS pullback
                    v.mul_(beta2).add_(g * g, alpha=1.0 - beta2)
                    v_hat = v / (1.0 - beta2 ** t)
                    if rms_damp > 0.0:
                        std = (v_hat + eps).sqrt()
                        std_rms = (std * std).mean().sqrt()
                        ratio = (std / (std_rms + eps)).clamp(0.25, 4.0)
                        inv_scale = ratio.pow(-rms_damp)
                        d_t = d_t * inv_scale

                    # Re-normalize strictly to polar Frobenius norm & apply Muon scale
                    d_t = d_t * (o_norm / (d_t.norm() + eps))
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
    """Construct PrismMD v2 with separate spectral-2D and AdamW-1D parameter groups."""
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
    return PrismMDv2(param_groups)
