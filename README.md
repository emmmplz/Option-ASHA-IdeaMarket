# Option-ASHA IdeaMarket v2

**Option-ASHA IdeaMarket v2** is an empirical research framework for **automated optimizer discovery by isolated LLM research agents**, combining:

1. **VersionTree (`delta = 0.005`)** — monotonic revision rollback guard preventing `v1 -> v2` code regressions.
2. **Multi-Fidelity ASHA (`eta = 2`, rungs `50 / 200 / 800 / 3200`)** — asynchronous successive halving under strict step budgets and a hard `1.5x` Muon wall-clock cap.
3. **LMSR Convex Call-Option Prediction Market & Persistent Capital (`G9`)** — automated market making with fractional Kelly sizing (`alpha = 0.25`), secondary-market early abandonment, convex excess-gain payoffs over Muon, and cross-episode critic capital persistence.

All 3-episode Benchmark A experiments (3 episodes x 3 held-out seeds = 9 evaluations per search protocol) were executed locally on a single **Intel Arc A750 (8GB, `torch.xpu`)**, and the codebase also supports **CUDA** and **CPU** automatically via `device: "auto"`.

---

## Key Results (Benchmark A, 3 Episodes x 3 Held-Out Seeds)

| Method / Strategy | Nominal Search Steps / Ep | Compute vs. Full | Held-Out Test Loss (Mean +/- SD, `ddof=1`) | Delta vs. Muon | Paired `p` vs. Muon |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `G0_AdamW` (`n=3` seeds) | 0 | — | `0.656280 +/- 0.004423` | `+0.024584` | — |
| `G0_Muon` (`n=3` seeds) | 0 | — | `0.631696 +/- 0.005215` | `0.000000` | — |
| `G5_vanilla_ideamarket` | 8,200 | `0.00%` | `0.634169 +/- 0.005710` | `+0.002473` | `0.2109` |
| `G5 + VersionTree` (offline) | 8,200 | `0.00%` | `0.630345 +/- 0.008633` | `-0.001351` | `0.5938` |
| `G6_asha_only` (`VT + ASHA`) | 6,200 | `-24.39%` | `0.623107 +/- 0.007216` | `-0.008589` | `0.0039` |
| `G8 / G9` (`Option-ASHA Full`) | 6,200 | `-24.39%` | `0.625369 +/- 0.004943` | `-0.006327` | `0.0039` |
| `Wildcard-2` (offline) | 6,200 | `-24.39%` | `0.623567 +/- 0.006669` | `-0.008129` | `0.0039` |
| **`Wildcard-3` (offline)** | **7,000*** | **`-14.63%`*** | **`0.621305 +/- 0.007933`** | **`-0.010391`** | **`0.0039`** |
| `G4_free_peer_review` (full) | 8,200 | `0.00%` | `0.618996 +/- 0.005809` | `-0.012700` | `0.0039` |

- **VersionTree (H1)**: Intercepted `6/15` (`40.00%`) degraded revisions (`100%` `delta`-bounded non-degradation) and rescued `3/3` final episode winners for `G8/G9`.
- **Component Attribution (`G5 -> G6`)**: ASHA pruning contributed `65.43%` (`-0.007237`, `p = 0.0313`) and VersionTree contributed `34.57%` (`-0.003824`, `p = 0.0313`).
- **Persistent Capital (`G9`)**: Concentrated `65.08%` of final market capital in the two best-calibrated critics (`Kendall's tau(-Brier, Capital) = +0.8000`, `n = 5`; Gini `0.0000 -> 0.2801`) and avoided `G8`'s local Episode-3 failure window at `lambda_1 in [0.24, 0.28]`.
- **Wall-Clock Compliance**: `9/9` (`100%`) finalist optimizers obeyed the hard `1.5x` Muon wall-clock limit (`337.90 s`).

![Group Performance and Compute-Performance Pareto Frontier](results/figures/fig1_group_performance_vs_compute.png)

Full Chinese research reports are included in:
- [ACADEMIC_REPORT.md](ACADEMIC_REPORT.md) — Full experimental & ablation report
- [ACADEMIC_REPORT_CONCISE.md](ACADEMIC_REPORT_CONCISE.md) — Concise report with inline figures

---

## Repository Structure

```text
.
├── configs/
│   └── benchmark_a.yaml                   # Benchmark A task, ASHA, and market hyperparameters
├── ideamarket_v2/
│   ├── analysis/metrics.py                # Bootstrap CI, Brier score, ECE, rank alignment, Wilcoxon
│   ├── benchmarks/
│   │   ├── optimizers.py                  # Muon (Newton-Schulz), SignSGD, Lion baselines
│   │   └── synthetic_task.py              # Ill-conditioned 0.45M Transformer Benchmark A
│   ├── market/lmsr.py                     # LMSR AMM, fractional Kelly, convex payoffs, persistent ledger
│   ├── sandbox/runner.py                  # Subprocess-isolated XPU/CUDA/CPU evaluator
│   └── scheduler/bridge.py                # VersionTree, composite scoring, ASHA promotion, JSON bridge
├── scripts/
│   ├── setup_xpu_env.py                   # Optional Intel Arc XPU conda env setup
│   ├── check_env.py / verify_xpu.py       # Device & PyTorch verification utilities
│   ├── smoke_test.py                      # End-to-end sanity test
│   ├── phase1_baseline.py                 # Phase 1 AdamW/Muon baselines & multi-fidelity correlation
│   ├── eval_batch.py / watcher.py         # Batch candidate evaluator & local job watcher
│   ├── settle_*_market.py / summarize_run*.py  # Episode 1-3 market settlement & summary scripts
│   ├── phase5_final_analysis.py           # Cross-episode statistical aggregation
│   ├── offline_ablation.py                # Component decomposition & lambda_1 sensitivity sweep
│   ├── supplementary_ablations.py         # lambda_2, Wildcard-2/3, critic calibration, delta & wall-clock
│   └── regenerate_publication_figures.py  # Reproduces all 5 publication-grade figures (300 DPI)
├── results/
│   ├── figures/                           # fig1 - fig5 (300 DPI PNGs)
│   ├── run1/ run2/ run3/                  # All 30 generated optimizer implementations & episode JSON logs
│   ├── phase1_report.json
│   ├── phase5_final_report.json
│   ├── offline_ablation_report.json
│   └── supplementary_ablations_report.json
├── ACADEMIC_REPORT.md
├── ACADEMIC_REPORT_CONCISE.md
├── EXPERIMENT_STATE.json
├── requirements.txt
└── LICENSE
```

---

## Quick Start & Reproduction

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

For Intel Arc XPU (`torch.xpu`) wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install numpy scipy pandas matplotlib pyyaml
```

### 2. Reproduce Offline Ablations & Publication Figures (CPU, Seconds)

All episode logs and generated optimizer codes are included under `results/`, so all statistical analyses and figures can be reproduced deterministically without a GPU:

```bash
python scripts/offline_ablation.py
python scripts/supplementary_ablations.py
python scripts/regenerate_publication_figures.py
```

### 3. Run Sandbox Smoke Test or Phase 1 Baselines (XPU / CUDA / CPU)

```bash
python scripts/smoke_test.py
python scripts/phase1_baseline.py
```

---

## Main Contributors

- **Lizao Peng**, **Haodong Wen** — IIIS, Tsinghua University

## License

This project is released under the [MIT License](LICENSE).
