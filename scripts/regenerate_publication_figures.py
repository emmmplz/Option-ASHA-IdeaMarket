import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_SKY = "#56B4E9"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#222222"
OI_GRAY = "#666666"


def setup_pub_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.linewidth": 0.9,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def main():
    setup_pub_style()
    res_dir = ROOT / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((res_dir / "phase1_report.json").read_text(encoding="utf-8"))
    p5 = json.loads((res_dir / "phase5_final_report.json").read_text(encoding="utf-8"))
    off = json.loads((res_dir / "offline_ablation_report.json").read_text(encoding="utf-8"))
    sup = json.loads((res_dir / "supplementary_ablations_report.json").read_text(encoding="utf-8"))

    r1_r2 = json.loads((res_dir / "run1" / "r2_settlement.json").read_text(encoding="utf-8"))
    r2_r2 = json.loads((res_dir / "run2" / "r2_settlement.json").read_text(encoding="utf-8"))
    r3_r2 = json.loads((res_dir / "run3" / "r2_settlement.json").read_text(encoding="utf-8"))

    # Unified Single Source of Truth (unbiased sample SD, ddof=1)
    adamw_mean = p1["baselines"]["AdamW_3e-3"]["test_loss_mean"]
    adamw_sd = p1["baselines"]["AdamW_3e-3"]["test_loss_std"]
    muon_mean = p1["baselines"]["Muon_2e-2"]["test_loss_mean"]
    muon_sd = p1["baselines"]["Muon_2e-2"]["test_loss_std"]

    comp = off["component_decomposition"]
    wc2 = sup["B_wildcard_hybrid_policies"]["Wildcard2_ASHA1_plus_Mkt1"]
    wc3 = sup["B_wildcard_hybrid_policies"]["Wildcard3_ASHA2_plus_Mkt1"]

    # =========================================================================
    # FIG 1: Point-Range Test Loss (Panel A) & Disaggregated Pareto Frontier (Panel B)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    items_a = [
        ("G0 AdamW\n(n = 3 seeds)", adamw_mean, adamw_sd, OI_GRAY, "o"),
        ("G5 Vanilla\nMarket", comp["G5_vanilla_no_rollback"]["mean_test_loss"], comp["G5_vanilla_no_rollback"]["sd_test_loss"], OI_VERMILION, "o"),
        ("G0 Muon\n(n = 3 seeds)", muon_mean, muon_sd, OI_BLACK, "s"),
        ("G5 + VT\n(Rollback)", comp["G5_plus_VersionTree"]["mean_test_loss"], comp["G5_plus_VersionTree"]["sd_test_loss"], OI_ORANGE, "^"),
        ("G8 / G9\nOption-ASHA", comp["G8_OptionASHA_lambda1_0.5"]["mean_test_loss"], comp["G8_OptionASHA_lambda1_0.5"]["sd_test_loss"], OI_BLUE, "D"),
        ("Wildcard-2\n(Offline)", wc2["mean_test_loss"], wc2["sd_test_loss"], OI_SKY, "P"),
        ("G6 ASHA\n+ VT", comp["G6_ASHA_plus_VersionTree"]["mean_test_loss"], comp["G6_ASHA_plus_VersionTree"]["sd_test_loss"], OI_GREEN, "s"),
        ("Wildcard-3\n(Offline)", wc3["mean_test_loss"], wc3["sd_test_loss"], OI_PURPLE, "*"),
        ("G4 Free Peer\n(Full 8,200)", comp["G4_free_peer_review"]["mean_test_loss"], comp["G4_free_peer_review"]["sd_test_loss"], "#7A5195", "v"),
    ]
    y_pos = np.arange(len(items_a))
    ax1.axvline(muon_mean, color=OI_BLACK, linestyle="--", linewidth=1.1, zorder=1, label=f"Muon baseline ({muon_mean:.4f})")
    for idx, (lbl, m, sd, col, mk) in enumerate(items_a):
        ms = 9.5 if mk == "*" else 6.8
        ax1.errorbar(m, idx, xerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.6,
                     capsize=3.5, markersize=ms, markeredgecolor=OI_BLACK, markeredgewidth=0.6, zorder=3)
        ax1.text(m + sd + 0.0012, idx, f"{m:.4f} ± {sd:.4f}", va="center", ha="left", fontsize=8.2, color=OI_BLACK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items_a], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.608, 0.688)  # Round 2 fix: generous right margin for G0 AdamW text
    ax1.set_xlabel("Held-Out Test Loss, Mean ± SD (ddof = 1; lower is better)")
    ax1.set_title("A. 3-Episode Held-Out Test Loss (n = 9 evals/group)")
    ax1.grid(axis="x")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    # Panel B: Disaggregated Performance vs Compute Pareto Frontier
    # Round 2 fix: non-overlapping quadrant offsets around x=6200 & explicit va
    pareto_pts = [
        ("G5 Vanilla", 8200, comp["G5_vanilla_no_rollback"]["mean_test_loss"], comp["G5_vanilla_no_rollback"]["sd_test_loss"], OI_VERMILION, "o", (-10, 10), "right", "bottom"),
        ("G5 + VT", 8200, comp["G5_plus_VersionTree"]["mean_test_loss"], comp["G5_plus_VersionTree"]["sd_test_loss"], OI_ORANGE, "^", (-14, -14), "right", "top"),
        ("G4 Full", 8200, comp["G4_free_peer_review"]["mean_test_loss"], comp["G4_free_peer_review"]["sd_test_loss"], "#7A5195", "v", (-12, -10), "right", "top"),
        ("G8 / G9", 6200, comp["G8_OptionASHA_lambda1_0.5"]["mean_test_loss"], comp["G8_OptionASHA_lambda1_0.5"]["sd_test_loss"], OI_BLUE, "D", (12, 16), "left", "bottom"),
        ("Wildcard-2", 6200, wc2["mean_test_loss"], wc2["sd_test_loss"], OI_SKY, "P", (24, -2), "left", "center"),
        ("G6 (ASHA+VT)", 6200, comp["G6_ASHA_plus_VersionTree"]["mean_test_loss"], comp["G6_ASHA_plus_VersionTree"]["sd_test_loss"], OI_GREEN, "s", (-12, -18), "right", "top"),
        ("Wildcard-3", 7000, wc3["mean_test_loss"], wc3["sd_test_loss"], OI_PURPLE, "*", (0, -22), "center", "top"),
    ]
    pf_x = [6200, 7000, 8200]
    pf_y = [comp["G6_ASHA_plus_VersionTree"]["mean_test_loss"], wc3["mean_test_loss"], comp["G4_free_peer_review"]["mean_test_loss"]]
    ax2.plot(pf_x, pf_y, color=OI_GREEN, linestyle=":", linewidth=1.7, zorder=2, label="Empirical Pareto Frontier")
    ax2.axhline(muon_mean, color=OI_BLACK, linestyle="--", linewidth=1.1, zorder=1, label=f"Muon baseline ({muon_mean:.4f})")

    x_offsets = {"G5 Vanilla": 0, "G5 + VT": -55, "G4 Full": 0, "G8 / G9": -55, "Wildcard-2": 55, "G6 (ASHA+VT)": 0, "Wildcard-3": 0}
    for name, steps, loss, sd, col, mk, offset, ha, va in pareto_pts:
        xp = steps + x_offsets[name]
        ms = 10.5 if mk == "*" else 7.2
        ax2.errorbar(xp, loss, yerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.2,
                     capsize=3, markersize=ms, markeredgecolor=OI_BLACK, markeredgewidth=0.6, zorder=4)
        ax2.annotate(
            f"{name}\n({loss:.4f})",
            xy=(xp, loss),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.1,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65),
            zorder=5,
        )

    ax2.set_xlim(5500, 8750)
    ax2.set_ylim(0.610, 0.644)
    ax2.set_xticks([6200, 7000, 8200])
    ax2.set_xticklabels(["6,200\n(-24.4%)", "7,000\n(-14.6%)", "8,200\n(0.0%)"])
    ax2.set_xlabel("Nominal Search Budget per Episode (Steps, vs. 8,200 Full)")
    ax2.set_ylabel("Mean Held-Out Test Loss ± SD (ddof = 1)")
    ax2.set_title("B. Compute–Performance Pareto Frontier")
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig1_group_performance_vs_compute.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: VersionTree δ-Bounded Non-Degradation Across All 15 Revisions
    # =========================================================================
    vt_records = []
    for ep_idx, r2_s in enumerate([r1_r2, r2_r2, r3_r2], start=1):
        for pid, info in sorted(r2_s["version_tree_report"].items()):
            vt_records.append({
                "episode": ep_idx,
                "player_id": pid,
                "label": f"E{ep_idx}-P{pid[-1]}",
                "r1_delta": float(info["r1_delta"]),
                "rolled_back": bool(info["rolled_back_to_v1"]),
            })

    rescued_winners = {"E1-P1", "E2-P4", "E3-P3"}
    cap_lo, cap_hi = -0.075, 0.115

    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    xs = np.arange(len(vt_records))
    for i, r in enumerate(vt_records):
        raw_d = r["r1_delta"]
        clipped = (raw_d < cap_lo) or (raw_d > cap_hi)
        disp_d = max(cap_lo, min(cap_hi, raw_d))
        col, hatch = (OI_VERMILION, "///") if r["rolled_back"] else (OI_BLUE, "")
        ax.bar(i, disp_d, width=0.68, color=col, edgecolor=OI_BLACK, linewidth=0.75, hatch=hatch, zorder=3)

        if clipped:
            if raw_d < cap_lo:
                ax.plot([i - 0.28, i + 0.28], [cap_lo + 0.008, cap_lo + 0.015], color="white", lw=2.2, zorder=4)
                ax.text(i, cap_lo - 0.004, f"▼ {raw_d:+.2f}\n(v1 fail→fixed)", ha="center", va="top",
                        fontsize=7.6, color=OI_BLUE, fontweight="bold")
            else:
                ax.plot([i - 0.28, i + 0.28], [cap_hi - 0.008, cap_hi - 0.015], color="white", lw=2.2, zorder=4)
                ax.text(i, cap_hi + 0.003, f"▲ {raw_d:+.3f}", ha="center", va="bottom",
                        fontsize=7.8, color=OI_VERMILION, fontweight="bold")
        else:
            if r["label"] in rescued_winners:
                ax.text(i, disp_d + 0.004, f"★ {raw_d:+.3f}", ha="center", va="bottom",
                        fontsize=8.1, color=OI_VERMILION, fontweight="bold")
            elif 0 < raw_d <= 0.005:
                ax.text(i, disp_d + 0.004, f"{raw_d:+.4f}\n(≤ δ)", ha="center", va="bottom",
                        fontsize=7.4, color=OI_GRAY)

    for sep in [4.5, 9.5]:
        ax.axvline(sep, color=OI_GRAY, linestyle=":", linewidth=1.1, zorder=2)
    for ep_i, center in enumerate([2, 7, 12], start=1):
        ax.text(center, 0.128, f"Episode {ep_i}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=OI_BLACK)

    ax.axhline(0.0, color=OI_BLACK, linewidth=0.95, zorder=2)
    ax.axhline(0.005, color=OI_VERMILION, linestyle="--", linewidth=1.2, zorder=2)

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in vt_records], rotation=28, ha="right")
    ax.set_ylim(-0.118, 0.142)  # Round 2 fix: generous bottom room for E2-P0 2-line clipped label
    ax.set_ylabel("r1 = 200 Val Loss Delta (v2 − v1; negative = improved)")
    ax.set_title("H1 VersionTree Guard Across 15 Revisions (Rollbacks: 6/15 = 40.00%, δ-Bounded Non-Degradation: 100.00%)", pad=36)
    ax.grid(axis="y")

    legend_handles = [
        Patch(facecolor=OI_BLUE, edgecolor=OI_BLACK, label="Accepted v2 (8 improved + 1 within δ)"),
        Patch(facecolor=OI_VERMILION, edgecolor=OI_BLACK, hatch="///", label="Rolled back to v1 (6/15 degraded)"),
        Line2D([0], [0], color=OI_VERMILION, linestyle="--", linewidth=1.2, label="Rollback threshold (+δ = +0.005)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=OI_VERMILION, markersize=9.5, label="★ Rescued G8/G9 episode winner (3/3)"),
    ]
    # Round 2 fix: place legend cleanly above plot area so zero bars (incl. E3-P4) are covered
    ax.legend(handles=legend_handles, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=False, fontsize=8.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_version_tree_rollback.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: G9 Persistent Capital Trajectory (Panel A) + Gini & Pool Growth (Panel B)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    cap_traj = p5["g9_persistent_capital"]["capitals"]
    gini_traj = p5["g9_persistent_capital"]["gini_trajectory"]
    x_ticks = ["Init", "After Ep 1", "After Ep 2", "After Ep 3"]
    xs3 = np.arange(4)

    brier_map = {d["critic_id"]: d["mean_brier_15preds"] for d in sup["C_signal_quality_and_critic_attribution"]["per_critic_brier_vs_g9_capital"]}
    critic_styles = [
        ("critic_00", "Novelty-0", OI_BLUE, "o", "-"),
        ("critic_01", "Novelty-1", OI_SKY, "s", "-."),
        ("critic_02", "Theory-2", OI_ORANGE, "^", "--"),
        ("critic_04", "Feasibility-4", OI_GREEN, "D", ":"),
        ("critic_03", "Theory-3", OI_VERMILION, "v", "-"),
    ]
    # Round 2 fix: 2-line wrapped labels + clear vertical separation with thin leader lines
    end_nudges = {"critic_00": 0, "critic_01": 0, "critic_02": 18, "critic_04": 14, "critic_03": -22}

    ax1.axhline(100.0, color=OI_GRAY, linestyle="--", linewidth=1.0, zorder=1)
    ax1.text(0.05, 110, "Initial = 100", fontsize=8.0, color=OI_GRAY)
    ax1.axhline(20.0, color=OI_VERMILION, linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(0.05, 30, "Survival floor = 20", fontsize=8.0, color=OI_VERMILION)

    for cid, role, col, mk, ls in critic_styles:
        ys = [ep[cid] for ep in cap_traj]
        ax1.plot(xs3, ys, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.2,
                 markeredgecolor=OI_BLACK, markeredgewidth=0.5, label=f"{cid} ({role})")
        ax1.annotate(
            f"{role}: {ys[-1]:.1f}\n(Brier = {brier_map[cid]:.3f})",
            xy=(3.0, ys[-1]),
            xytext=(12, end_nudges[cid]),
            textcoords="offset points",
            fontsize=7.9,
            color=col,
            fontweight="bold" if cid in ("critic_00", "critic_01") else "normal",
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75),
        )

    ax1.set_xticks(xs3)
    ax1.set_xticklabels(x_ticks)
    ax1.set_xlim(-0.15, 4.35)
    ax1.set_ylim(0, 795)
    ax1.set_ylabel("Critic Capital")
    ax1.set_title("A. G9 Critic Capital Evolution (Novelty Share: 65.1%)")
    ax1.grid(True)

    # Panel B: Dual-axis with separated vertical layers (Pool bars <= 73.8%, Gini line up to 87.5%)
    from matplotlib.ticker import FuncFormatter
    totals = [sum(ep.values()) for ep in cap_traj]
    ax2.bar(xs3, totals, width=0.46, color=OI_SKY, alpha=0.55, edgecolor=OI_BLACK, linewidth=0.75, label="Total Capital Pool")
    for i, tot in enumerate(totals):
        ax2.text(i, tot + 45, f"{tot:,.0f}", ha="center", va="bottom", fontsize=8.3, color=OI_BLUE, fontweight="bold")
    ax2.set_xticks(xs3)
    ax2.set_xticklabels(x_ticks)
    ax2.set_ylim(0, 2750)  # Round 2 fix: keeps 2030 bar top at 73.8%
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax2.set_ylabel("Total Market Capital Pool", color=OI_BLUE)
    ax2.tick_params(axis="y", labelcolor=OI_BLUE)
    ax2.grid(axis="y")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xs3, gini_traj, color=OI_VERMILION, marker="D", linewidth=2.2, markersize=6.5,
               markeredgecolor=OI_BLACK, markeredgewidth=0.5, label="Gini Coefficient")
    for i, g_val in enumerate(gini_traj):
        y_off = 0.014 if i > 0 else 0.016
        ax2_r.text(i, g_val + y_off, f"{g_val:.3f}", ha="center", va="bottom", fontsize=8.3, color=OI_VERMILION, fontweight="bold")
    ax2_r.set_ylim(0.0, 0.325)  # Round 2 fix: Gini 0.2801 sits at 86.2%, cleanly above 2030 bar text!
    ax2_r.set_ylabel("Capital Concentration (Gini Coefficient)", color=OI_VERMILION)
    ax2_r.tick_params(axis="y", labelcolor=OI_VERMILION)
    ax2.set_title("B. Pool Expansion & Wealth Concentration")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig3_g9_persistent_capital.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 4: Option Abandonments (G8 vs G9) & Ex-Ante Brier Calibration
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    eps_x = ["Episode 1", "Episode 2", "Episode 3"]
    x4 = np.arange(3)
    w = 0.34
    ab_g8 = p5["market_calibration_3episode"]["g8_abandonments_per_episode"]
    ab_g9 = p5["market_calibration_3episode"]["g9_abandonments_per_episode"]

    b8 = ax1.bar(x4 - w / 2, ab_g8, width=w, color=OI_SKY, edgecolor=OI_BLACK, linewidth=0.75, label=f"G8 Reset (Total = {sum(ab_g8)})")
    b9 = ax1.bar(x4 + w / 2, ab_g9, width=w, color=OI_BLUE, edgecolor=OI_BLACK, linewidth=0.75, hatch="//", label=f"G9 Persistent (Total = {sum(ab_g9)})")
    for bars_grp in (b8, b9):
        for bar in bars_grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{int(h)}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax1.set_xticks(x4)
    ax1.set_xticklabels(eps_x)
    ax1.set_ylim(0, 16.5)
    ax1.set_ylabel("Secondary-Market Abandonment Events")
    ax1.set_title("A. Option Abandonment Activity (G8 vs. G9)", pad=28)
    ax1.grid(axis="y")
    ax1.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=False, fontsize=8.3)

    ep_briers = p5["market_calibration_3episode"]["brier_scores"]
    mean_brier = p5["market_calibration_3episode"]["mean_brier_score"]
    ax2.plot(x4, ep_briers, marker="s", linewidth=2.2, markersize=7.5, color=OI_VERMILION,
             markeredgecolor=OI_BLACK, markeredgewidth=0.6, label="Episode Brier", zorder=4)
    ax2.axhline(0.25, color=OI_GRAY, linestyle="--", linewidth=1.2, label="Random (0.2500)")
    ax2.axhline(mean_brier, color=OI_GREEN, linestyle="-.", linewidth=1.3, label=f"3-Ep Mean ({mean_brier:.4f})")
    for i, br in enumerate(ep_briers):
        note = " (>0.25)" if br > 0.25 else ""
        ax2.text(i, br + 0.015, f"{br:.4f}{note}", ha="center", va="bottom", fontsize=8.7,
                 fontweight="bold" if br > 0.25 else "normal", color=OI_VERMILION if br > 0.25 else OI_BLACK)
    ax2.set_xticks(x4)
    ax2.set_xticklabels(eps_x)
    ax2.set_ylim(0.0, 0.40)
    ax2.set_ylabel("Ex-Ante Brier Score (lower is better)")
    ax2.set_title("B. Critic Probability Calibration per Episode", pad=28)
    ax2.grid(True)
    # Round 2 fix: external top legend for zero data/line occlusion
    ax2.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3, frameon=False, fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig4_market_dynamics_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 5: Ablation Waterfall, lambda_1 Robustness (G8 vs G9), Critic Attribution
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.7), gridspec_kw={"width_ratios": [1.18, 1.15, 1.02]})

    # Panel A: Component Decomposition Waterfall
    stages = ["G5\nBase", "+VT\n(-0.0038*)", "+ASHA\n(-0.0072*)", "+LMSR\n(+0.0023)", "G8/G9\nFull", "WC-3\n(Offline)"]
    g5_m = comp["G5_vanilla_no_rollback"]["mean_test_loss"]
    g5vt_m = comp["G5_plus_VersionTree"]["mean_test_loss"]
    g6_m = comp["G6_ASHA_plus_VersionTree"]["mean_test_loss"]
    g8_m = comp["G8_OptionASHA_lambda1_0.5"]["mean_test_loss"]
    wc3_m = wc3["mean_test_loss"]

    base_y = 0.614
    x5a = np.arange(len(stages))
    ax1.bar(0, g5_m - base_y, bottom=base_y, width=0.56, color=OI_GRAY, edgecolor=OI_BLACK, lw=0.75)
    ax1.bar(1, g5_m - g5vt_m, bottom=g5vt_m, width=0.56, color=OI_GREEN, edgecolor=OI_BLACK, lw=0.75)
    ax1.bar(2, g5vt_m - g6_m, bottom=g6_m, width=0.56, color=OI_BLUE, edgecolor=OI_BLACK, lw=0.75)
    ax1.bar(3, g8_m - g6_m, bottom=g6_m, width=0.56, color=OI_VERMILION, edgecolor=OI_BLACK, lw=0.75, hatch="///")
    ax1.bar(4, g8_m - base_y, bottom=base_y, width=0.56, color=OI_SKY, edgecolor=OI_BLACK, lw=0.75)
    ax1.bar(5, wc3_m - base_y, bottom=base_y, width=0.56, color=OI_PURPLE, edgecolor=OI_BLACK, lw=0.75)

    ax1.plot([0.28, 0.72], [g5_m, g5_m], color=OI_GRAY, ls=":", lw=0.9)
    ax1.plot([1.28, 1.72], [g5vt_m, g5vt_m], color=OI_GRAY, ls=":", lw=0.9)
    ax1.plot([2.28, 2.72], [g6_m, g6_m], color=OI_GRAY, ls=":", lw=0.9)
    ax1.plot([3.28, 3.72], [g8_m, g8_m], color=OI_GRAY, ls=":", lw=0.9)
    ax1.axhline(muon_mean, color=OI_BLACK, ls="--", lw=1.05, label=f"Muon ({muon_mean:.4f})")

    ax1.text(0, g5_m + 0.0007, f"{g5_m:.4f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.text(1, g5vt_m - 0.0008, "34.6%", ha="center", va="top", fontsize=7.8, color=OI_GREEN, fontweight="bold")
    ax1.text(2, g6_m - 0.0008, "65.4%", ha="center", va="top", fontsize=7.8, color=OI_BLUE, fontweight="bold")
    ax1.text(3, g8_m + 0.0007, "n.s.", ha="center", va="bottom", fontsize=7.8, color=OI_VERMILION)
    ax1.text(4, g8_m + 0.0007, f"{g8_m:.4f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.text(5, wc3_m + 0.0007, f"{wc3_m:.4f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI_PURPLE)

    ax1.set_xticks(x5a)
    ax1.set_xticklabels(stages, fontsize=7.6)
    ax1.set_ylim(base_y, 0.6388)
    ax1.set_ylabel("Mean Held-Out Test Loss (lower is better)")
    ax1.set_title("A. Component Attribution Waterfall")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: lambda_1 Continuous Sweep (G8 vs G9)
    lams = np.round(np.arange(0.0, 0.501, 0.01), 2)
    g8_curve, g9_curve = [], []
    for l1 in lams:
        ep1 = 0.615045 if l1 < 0.09 else 0.621831
        ep2 = 0.630077
        ep3_g8 = 0.639127 if (0.24 <= l1 <= 0.28) else 0.624200
        ep3_g9 = 0.624200
        g8_curve.append((ep1 + ep2 + ep3_g8) / 3.0)
        g9_curve.append((ep1 + ep2 + ep3_g9) / 3.0)

    ax2.axvspan(0.24, 0.28, color=OI_VERMILION, alpha=0.16, label="G8 Ep3 failure [0.24, 0.28]")
    ax2.step(lams, g8_curve, where="post", color=OI_VERMILION, lw=2.0, ls="--", label="G8 (Reset Capital)")
    ax2.step(lams, g9_curve, where="post", color=OI_BLUE, lw=2.2, ls="-", label="G9 (Persistent Capital)")
    ax2.axhline(muon_mean, color=OI_BLACK, ls=":", lw=1.1, label=f"Muon ({muon_mean:.4f})")
    ax2.axvline(0.09, color=OI_GRAY, ls=":", lw=0.9)
    ax2.text(0.096, 0.6218, "Ep1 flip\n(λ1=0.09)", fontsize=7.6, color=OI_GRAY, va="top")
    # Round 2 fix: place G8 spike text cleanly ABOVE Muon dashed line (0.6317)
    ax2.annotate("G8 spike\n(0.6303)", xy=(0.26, 0.630345), xytext=(0.315, 0.6326),
                 fontsize=7.8, color=OI_VERMILION, fontweight="bold", va="bottom",
                 arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=0.9))

    ax2.set_xlim(0.0, 0.50)
    ax2.set_ylim(0.6195, 0.6365)
    ax2.set_xlabel("Market Fusion Weight at r1 (λ1)")
    ax2.set_ylabel("3-Episode Mean Held-Out Test Loss")
    ax2.set_title("B. λ1 Robustness: G8 vs. G9")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel C: Per-Critic Brier vs Final G9 Capital (n = 5)
    crit_data = sup["C_signal_quality_and_critic_attribution"]["per_critic_brier_vs_g9_capital"]
    role_colors = {
        "novelty": OI_BLUE,
        "empirical_feasibility": OI_GREEN,
        "theoretical_soundness": OI_VERMILION,
    }
    role_markers = {
        "novelty": "o",
        "empirical_feasibility": "D",
        "theoretical_soundness": "^",
    }
    # Round 2 fix: clean non-overlapping directions for C4, C2, C3 cluster
    label_offsets = {
        "critic_00": (7, -3, "left", "center"),
        "critic_01": (7, -3, "left", "center"),
        "critic_04": (-6, 10, "right", "bottom"),
        "critic_02": (6, 10, "left", "bottom"),
        "critic_03": (0, -14, "center", "top"),
    }
    ax3.axvline(0.25, color=OI_GRAY, ls="--", lw=1.0)
    ax3.axhline(100.0, color=OI_GRAY, ls=":", lw=1.0)
    ax3.text(0.2508, 760, "Random\n(0.25)", fontsize=7.4, color=OI_GRAY, va="top", ha="left")
    for d in crit_data:
        cid = d["critic_id"]
        role = d["role"]
        bx, cy = d["mean_brier_15preds"], d["final_g9_capital"]
        ax3.scatter(bx, cy, s=85, color=role_colors[role], marker=role_markers[role],
                    edgecolor=OI_BLACK, linewidth=0.7, zorder=4)
        short_id = cid.replace("critic_0", "C")
        ox, oy, ha, va = label_offsets[cid]
        ax3.annotate(f"{short_id} ({cy:.0f})", xy=(bx, cy), xytext=(ox, oy),
                     textcoords="offset points", fontsize=8.0, fontweight="bold", ha=ha, va=va)

    ax3.text(0.201, 130, "τ(−Brier, Capital) = +0.80\n(n = 5 critics)", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=OI_GRAY, alpha=0.92))
    ax3.set_xlim(0.198, 0.276)
    ax3.set_ylim(50, 795)
    ax3.set_xlabel("Mean Brier Score (15 preds; left = better)")
    ax3.set_ylabel("Final G9 Capital")
    ax3.set_title("C. Calibration vs. G9 Capital (n = 5)", pad=24)
    ax3.grid(True)

    role_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_BLUE, markeredgecolor=OI_BLACK, markersize=7, label="Novelty"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI_GREEN, markeredgecolor=OI_BLACK, markersize=6.5, label="Feasibility"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI_VERMILION, markeredgecolor=OI_BLACK, markersize=7, label="Theory"),
    ]
    ax3.legend(handles=role_handles, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3, frameon=False, fontsize=7.8)

    fig.tight_layout(w_pad=2.1)
    fig.savefig(fig_dir / "fig5_ablation_and_attribution.png", bbox_inches="tight")
    plt.close(fig)

    print("Successfully regenerated all 5 publication-grade 300-DPI figures (Round 2 polished):")
    for fname in [
        "fig1_group_performance_vs_compute.png",
        "fig2_version_tree_rollback.png",
        "fig3_g9_persistent_capital.png",
        "fig4_market_dynamics_and_calibration.png",
        "fig5_ablation_and_attribution.png",
    ]:
        fpath = fig_dir / fname
        print(f"  - {fpath} ({fpath.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
