import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon


def bootstrap_ci(values: Sequence[float], n_resamples: int = 10000, alpha: float = 0.05, seed: int = 2026) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * (alpha / 2)))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 5) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def rank_alignment(market_prices: Sequence[float], held_out_losses: Sequence[float]) -> Dict[str, float]:
    """Higher market price should align with lower held-out loss (-loss)."""
    neg_loss = [-float(x) for x in held_out_losses]
    tau, p_tau = kendalltau(market_prices, neg_loss)
    rho, p_rho = spearmanr(market_prices, neg_loss)
    return {
        "kendall_tau": round(float(tau), 4) if not math.isnan(tau) else 0.0,
        "p_tau": round(float(p_tau), 4) if not math.isnan(p_tau) else 1.0,
        "spearman_rho": round(float(rho), 4) if not math.isnan(rho) else 0.0,
        "p_rho": round(float(p_rho), 4) if not math.isnan(p_rho) else 1.0,
    }


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diffs, 0.0) or len(diffs) < 2:
        return {"stat": 0.0, "p_value": 1.0}
    stat, pval = wilcoxon(diffs)
    return {"stat": round(float(stat), 4), "p_value": round(float(pval), 6)}
