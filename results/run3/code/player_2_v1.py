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


class PolarAdamCWD(Optimizer):
    """Orthogonalized Adam with Cautious Decoupled Weight Decay (PolarAdam-CWD)."""

    def __init__(
        self,
        params,
        lr: float = 0.018,
        adamw_lr: float = 3e-3,
        betas=(0.90, 0.99),
        adamw_betas=(0.90, 0.999),
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        min_matrix_dim: int = 8,
    ):
        defaults = dict(
            lr=lr,
            initial_lr=lr,
            adamw_lr=adamw_lr,
            betas=betas,
            adamw_betas=adamw_betas,
            ns_steps=ns_steps,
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

            b1, b2 = group["betas"]
            wb1, wb2 = group["adamw_betas"]
            ns_steps = group["ns_steps"]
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
                    state["m"] = torch.zeros_like(p, dtype=torch.float32)
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                t = state["step"]
                g = grad.float()
                m = state["m"]
                v = state["v"]

                if is_matrix:
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).add_(g * g, alpha=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    adam_dir = m_hat / (v_hat.sqrt().add_(eps))

                    u_ns = adam_dir.to(p.dtype) if p.dtype in (torch.bfloat16, torch.float32) else adam_dir
                    orth = _polar_express_ns(u_ns, steps=ns_steps)

                    if wd != 0.0:
                        mask = (orth * p > 0).to(p.dtype)
                        p.addcmul_(p, mask, value=-(lr * (2.0 * wd)))

                    aspect = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(orth, alpha=-(lr * aspect))
                else:
                    m.mul_(wb1).add_(g, alpha=1.0 - wb1)
                    v.mul_(wb2).add_(g * g, alpha=1.0 - wb2)
                    m_hat = m / (1.0 - wb1 ** t)
                    v_hat = v / (1.0 - wb2 ** t)
                    upd = m_hat / (v_hat.sqrt().add_(eps))

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def build_optimizer(model: torch.nn.Module) -> Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return PolarAdamCWD(
        params,
        lr=0.018,
        adamw_lr=3e-3,
        betas=(0.90, 0.99),
        adamw_betas=(0.90, 0.999),
        ns_steps=5,
        weight_decay=0.01,
        eps=1e-8,
        min_matrix_dim=8,
    )
