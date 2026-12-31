"""
Offline Ablation Analysis for Option-ASHA IdeaMarket v2 (Benchmark A, 3 Episodes)
1. Sweeps lambda_1 in [0.5, 0.4, 0.3, 0.2, 0.1, 0.0] (plus exact flip-point scan)
   to measure impact on G8/G9 r1->r2 promotion, r2->r3 winner, and 3-seed held-out test loss.
2. Decomposes the exact net contribution of:
   - VersionTree rollback (G5 vs G5+VersionTree)
   - ASHA empirical pruning & compute savings (G5+VersionTree vs G6)
   - LMSR option market weighting (G6 vs G8/G9 across lambda_1)
Saves structured JSON report to results/offline_ablation_report.json.
"""

import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ideamarket_v2.scheduler.bridge import (
    compute_composite_scores,
    select_asha_promotions,
)

MUON_TEST_LOSS = 0.631696
MUON_SEEDS_VALS = None  # Will load from phase1_report.json if available


def exact_paired_sign_flip_pvalue(diffs):
    """Exact two-sided paired sign-flip permutation test p-value."""
    n = len(diffs)
    obs = abs(sum(diffs))
    extreme = 0
    total = 1 << n
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += diffs[i] if (mask & (1 << i)) else -diffs[i]
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return extreme / total


def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return round(lo, 6), round(hi, 6)


def load_run_data(run_idx):
    run_dir = ROOT / "results" / f"run{run_idx}"
    r1_settle = json.loads((run_dir / "r1_settlement.json").read_text(encoding="utf-8"))
    r2_settle = json.loads((run_dir / "r2_settlement.json").read_text(encoding="utf-8"))
    r1_eval = json.loads((run_dir / "eval_r1.json").read_text(encoding="utf-8"))
    r3_eval = json.loads((run_dir / "eval_r3_heldout.json").read_text(encoding="utf-8"))

    # Valid players (passed r0 smoke gate & non-diverged)
    ok_map = {}
    for row in r1_eval["results"]:
        pid = row["player_id"]
        ok_map[pid] = bool(row.get("ok", True)) and (float(row["val_loss_mean"]) < 50.0)

    r1_val_losses = {
        pid: float(v)
        for pid, v in r1_settle["r1_val_losses"].items()
        if ok_map.get(pid, False)
    }

    g8_r1_prices = {
        pid: float(v)
        for pid, v in r1_settle["g8_option_prices"].items()
        if pid in r1_val_losses
    }
    if "g9_option_prices" in r1_settle:
        g9_r1_prices = {
            pid: float(v)
            for pid, v in r1_settle["g9_option_prices"].items()
            if pid in r1_val_losses
        }
    else:
        g9_r1_prices = dict(g8_r1_prices)

    # Effective r2 losses with VersionTree rollback & active version
    vt_report = r2_settle["version_tree_report"]
    eff_r2_losses = {
        pid: float(info["effective_r2_loss_with_rollback"])
        for pid, info in vt_report.items()
    }
    active_ver = {pid: info["active_version"] for pid, info in vt_report.items()}
    rolled_back = {pid: bool(info["rolled_back_to_v1"]) for pid, info in vt_report.items()}

    g8_r2_prices = {pid: float(v) for pid, v in r2_settle["g8_r2_option_prices"].items()}
    if "g9_r2_option_prices" in r2_settle:
        g9_r2_prices = {pid: float(v) for pid, v in r2_settle["g9_r2_option_prices"].items()}
    else:
        g9_r2_prices = dict(g8_r2_prices)

    # Map (player_id, version_id) -> 3-seed test losses from eval_r3_heldout.json
    heldout_map = {}
    for row in r3_eval["results"]:
        key = (row["player_id"], row["version_id"])
        seeds = [float(r["test_loss"]) for r in row["runs"]]
        heldout_map[key] = {
            "test_loss_mean": float(row["test_loss_mean"]),
            "val_loss_mean": float(row["val_loss_mean"]),
            "seeds": seeds,
            "candidate_id": row["candidate_id"],
        }

    return {
        "run_idx": run_idx,
        "r1_val_losses": r1_val_losses,
        "g8_r1_prices": g8_r1_prices,
        "g9_r1_prices": g9_r1_prices,
        "eff_r2_losses": eff_r2_losses,
        "active_ver": active_ver,
        "rolled_back": rolled_back,
        "g8_r2_prices": g8_r2_prices,
        "g9_r2_prices": g9_r2_prices,
        "g5_top_player": r2_settle["g5_top_priced_v2_no_rollback"],
        "g4_best_v2_player": r2_settle["g4_best_v2_no_rollback"],
        "heldout_map": heldout_map,
        "vt_report": vt_report,
    }


def simulate_episode(run_data, group, lambda_1, lambda_2=0.2):
    r1_prices = run_data["g8_r1_prices"] if group == "G8" else run_data["g9_r1_prices"]
    r2_prices = run_data["g8_r2_prices"] if group == "G8" else run_data["g9_r2_prices"]

    comp_r1 = compute_composite_scores(run_data["r1_val_losses"], r1_prices, lambda_k=lambda_1)
    promo_r2 = select_asha_promotions(comp_r1, eta=2, min_promote=2)

    pool_r2_losses = {pid: run_data["eff_r2_losses"][pid] for pid in promo_r2}
    comp_r2 = compute_composite_scores(pool_r2_losses, r2_prices, lambda_k=lambda_2)
    promo_r3 = select_asha_promotions(comp_r2, eta=2, min_promote=1)
    winner_pid = promo_r3[0]
    winner_ver = run_data["active_ver"][winner_pid]
    heldout = run_data["heldout_map"].get((winner_pid, winner_ver))

    return {
        "r1_scores": {k: round(v, 4) for k, v in comp_r1.items()},
        "promoted_to_r2": promo_r2,
        "r2_scores": {k: round(v, 4) for k, v in comp_r2.items()},
        "winner_player": winner_pid,
        "winner_version": winner_ver,
        "rolled_back": run_data["rolled_back"][winner_pid],
        "r2_effective_val_loss": round(run_data["eff_r2_losses"][winner_pid], 6),
        "heldout_evaluated": heldout is not None,
        "test_loss_mean": round(heldout["test_loss_mean"], 6) if heldout else None,
        "test_loss_seeds": heldout["seeds"] if heldout else None,
    }


def summarize_seeds(all_seeds, ref_muon_seeds=None, ref_g5_seeds=None, ref_g6_seeds=None):
    mean_v = sum(all_seeds) / len(all_seeds)
    sd_v = statistics.stdev(all_seeds)
    ci_lo, ci_hi = bootstrap_ci(all_seeds)
    out = {
        "n_seeds": len(all_seeds),
        "mean_test_loss": round(mean_v, 6),
        "sd_test_loss": round(sd_v, 6),
        "ci_95": [ci_lo, ci_hi],
        "delta_vs_muon": round(mean_v - MUON_TEST_LOSS, 6),
    }
    if ref_muon_seeds is not None:
        diffs = [a - b for a, b in zip(all_seeds, ref_muon_seeds)]
        out["p_vs_muon"] = round(exact_paired_sign_flip_pvalue(diffs), 6)
    if ref_g5_seeds is not None:
        diffs = [a - b for a, b in zip(all_seeds, ref_g5_seeds)]
        out["delta_vs_g5"] = round(sum(diffs) / len(diffs), 6)
        out["p_vs_g5"] = round(exact_paired_sign_flip_pvalue(diffs), 6)
    if ref_g6_seeds is not None:
        diffs = [a - b for a, b in zip(all_seeds, ref_g6_seeds)]
        out["delta_vs_g6"] = round(sum(diffs) / len(diffs), 6)
        out["p_vs_g6"] = round(exact_paired_sign_flip_pvalue(diffs), 6)
    return out


def main():
    runs = [load_run_data(i) for i in (1, 2, 3)]

    # Load Muon 3-seed baseline repeated across 3 episodes for paired sign-flip tests
    p1 = json.loads((ROOT / "results" / "phase1_report.json").read_text(encoding="utf-8"))
    muon_key = next(k for k in p1["baselines"] if "Muon" in k)
    muon_3seeds = [float(r["test_loss"]) for r in p1["baselines"][muon_key]["runs"]]
    muon_9seeds = muon_3seeds * 3

    # Collect baseline G5 (no rollback), G6 (ASHA only), G4 (no rollback), and G5+VersionTree
    g5_seeds, g5_vt_seeds, g6_seeds, g4_seeds = [], [], [], []
    g5_vt_episodes = []
    g4_vt_check = []

    for rd in runs:
        # G5 without rollback (always v2)
        g5_pid = rd["g5_top_player"]
        g5_ho = rd["heldout_map"][(g5_pid, "v2")]
        g5_seeds.extend(g5_ho["seeds"])

        # G5 + VersionTree (same top-priced player, but uses active_ver from VersionTree)
        g5_vt_ver = rd["active_ver"][g5_pid]
        g5_vt_ho = rd["heldout_map"].get((g5_pid, g5_vt_ver))
        g5_vt_seeds.extend(g5_vt_ho["seeds"])
        g5_vt_episodes.append({
            "episode": rd["run_idx"],
            "player_id": g5_pid,
            "g5_no_rb_version": "v2",
            "g5_no_rb_test_loss": round(g5_ho["test_loss_mean"], 6),
            "g5_vt_version": g5_vt_ver,
            "rolled_back": rd["rolled_back"][g5_pid],
            "g5_vt_test_loss": round(g5_vt_ho["test_loss_mean"], 6),
            "rollback_test_gain": round(g5_ho["test_loss_mean"] - g5_vt_ho["test_loss_mean"], 6),
        })

        # G6 (lambda_1=0.0, lambda_2=0.0)
        sim_g6 = simulate_episode(rd, "G8", lambda_1=0.0, lambda_2=0.0)
        g6_seeds.extend(sim_g6["test_loss_seeds"])

        # G4 (best v2 without rollback) & check if G4 + VersionTree differs
        g4_pid = rd["g4_best_v2_player"]
        g4_ho = rd["heldout_map"][(g4_pid, "v2")]
        g4_seeds.extend(g4_ho["seeds"])
        best_eff_pid = min(rd["eff_r2_losses"].items(), key=lambda kv: kv[1])[0]
        g4_vt_check.append({
            "episode": rd["run_idx"],
            "g4_best_v2": g4_pid,
            "best_effective_with_vt": best_eff_pid,
            "best_effective_version": rd["active_ver"][best_eff_pid],
            "differs": (g4_pid != best_eff_pid) or (rd["active_ver"][best_eff_pid] != "v2"),
        })

    # 1. Sweep lambda_1 in [0.5, 0.4, 0.3, 0.2, 0.1, 0.0] (with lambda_2=0.2 fixed)
    lambda_grid = [0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    sweep_results = {}
    for group in ("G8", "G9"):
        sweep_results[group] = {}
        for lam1 in lambda_grid:
            ep_res = [simulate_episode(rd, group, lambda_1=lam1, lambda_2=0.2) for rd in runs]
            all_eval = all(e["heldout_evaluated"] for e in ep_res)
            summary = None
            if all_eval:
                seeds = []
                for e in ep_res:
                    seeds.extend(e["test_loss_seeds"])
                summary = summarize_seeds(seeds, muon_9seeds, g5_seeds, g6_seeds)
            sweep_results[group][f"{lam1:.1f}"] = {
                "lambda_1": lam1,
                "lambda_2": 0.2,
                "episodes": ep_res,
                "all_heldout_evaluated": all_eval,
                "summary": summary,
            }

    # Fine-grained flip-point scan for lambda_1 in [0.00, 0.50] step 0.01
    flip_points = {}
    for group in ("G8", "G9"):
        flip_points[group] = {}
        for rd in runs:
            prev_sig = None
            transitions = []
            for k in range(51):
                lam1 = round(k * 0.01, 2)
                res = simulate_episode(rd, group, lambda_1=lam1, lambda_2=0.2)
                sig = (tuple(sorted(res["promoted_to_r2"])), res["winner_player"], res["winner_version"])
                if sig != prev_sig:
                    transitions.append({
                        "from_lambda_1": lam1,
                        "promoted_to_r2": res["promoted_to_r2"],
                        "winner": f"{res['winner_player']}_{res['winner_version']}",
                        "test_loss_mean": res["test_loss_mean"],
                    })
                    prev_sig = sig
            flip_points[group][f"run{rd['run_idx']}"] = transitions

    # 2. Component Decomposition Table
    g8_lam05_seeds = []
    for e in sweep_results["G8"]["0.5"]["episodes"]:
        g8_lam05_seeds.extend(e["test_loss_seeds"])

    g8_lam02_seeds = []
    for e in sweep_results["G8"]["0.2"]["episodes"]:
        g8_lam02_seeds.extend(e["test_loss_seeds"])

    decomposition = {
        "G5_vanilla_no_rollback": {
            "steps": 8200,
            **summarize_seeds(g5_seeds, muon_9seeds, g5_seeds, g6_seeds),
        },
        "G5_plus_VersionTree": {
            "steps": 8200,
            **summarize_seeds(g5_vt_seeds, muon_9seeds, g5_seeds, g6_seeds),
            "episodes": g5_vt_episodes,
        },
        "G6_ASHA_plus_VersionTree": {
            "steps": 6200,
            **summarize_seeds(g6_seeds, muon_9seeds, g5_seeds, g6_seeds),
        },
        "G8_OptionASHA_lambda1_0.5": {
            "steps": 6200,
            **summarize_seeds(g8_lam05_seeds, muon_9seeds, g5_seeds, g6_seeds),
        },
        "G8_OptionASHA_lambda1_0.2": {
            "steps": 6200,
            **summarize_seeds(g8_lam02_seeds, muon_9seeds, g5_seeds, g6_seeds),
        },
        "G4_free_peer_review": {
            "steps": 8200,
            **summarize_seeds(g4_seeds, muon_9seeds, g5_seeds, g6_seeds),
        },
        "incremental_deltas": {
            "VersionTree_alone_on_G5": {
                "delta_test_loss": round(
                    (sum(g5_vt_seeds) - sum(g5_seeds)) / len(g5_seeds), 6
                ),
                "p_value": round(
                    exact_paired_sign_flip_pvalue([a - b for a, b in zip(g5_vt_seeds, g5_seeds)]), 6
                ),
                "compute_change_pct": 0.0,
            },
            "ASHA_pruning_on_G5_VT": {
                "delta_test_loss": round(
                    (sum(g6_seeds) - sum(g5_vt_seeds)) / len(g6_seeds), 6
                ),
                "p_value": round(
                    exact_paired_sign_flip_pvalue([a - b for a, b in zip(g6_seeds, g5_vt_seeds)]), 6
                ),
                "compute_change_pct": -24.39,
            },
            "LMSR_market_lambda1_0.5_vs_G6": {
                "delta_test_loss": round(
                    (sum(g8_lam05_seeds) - sum(g6_seeds)) / len(g6_seeds), 6
                ),
                "p_value": round(
                    exact_paired_sign_flip_pvalue([a - b for a, b in zip(g8_lam05_seeds, g6_seeds)]), 6
                ),
                "compute_change_pct": 0.0,
            },
            "LMSR_market_lambda1_0.2_vs_G6": {
                "delta_test_loss": round(
                    (sum(g8_lam02_seeds) - sum(g6_seeds)) / len(g6_seeds), 6
                ),
                "p_value": round(
                    exact_paired_sign_flip_pvalue([a - b for a, b in zip(g8_lam02_seeds, g6_seeds)]), 6
                ),
                "compute_change_pct": 0.0,
            },
        },
        "g4_vt_check": g4_vt_check,
    }

    report = {
        "lambda_1_sweep": sweep_results,
        "lambda_1_flip_points": flip_points,
        "component_decomposition": decomposition,
    }

    out_path = ROOT / "results" / "offline_ablation_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty console summary
    print("=== 1. LAMBDA_1 SWEEP (lambda_2 = 0.2 fixed) ===")
    for group in ("G8", "G9"):
        print(f"\n[{group}]")
        for lam_str, data in sweep_results[group].items():
            eps = " | ".join(
                f"Ep{i+1}:{e['promoted_to_r2']}->{e['winner_player']}_{e['winner_version']}({e['test_loss_mean']})"
                for i, e in enumerate(data["episodes"])
            )
            sm = data["summary"]
            if sm:
                print(
                    f"  lambda_1={lam_str}: mean={sm['mean_test_loss']:.6f} +/- {sm['sd_test_loss']:.6f} "
                    f"(vs Muon={sm['delta_vs_muon']:+.6f}, p={sm['p_vs_muon']:.4f}; vs G6={sm['delta_vs_g6']:+.6f}) || {eps}"
                )
            else:
                print(f"  lambda_1={lam_str}: [partial heldout] || {eps}")

    print("\n=== 2. EXACT FLIP POINTS (lambda_1 in [0.00, 0.50]) ===")
    for group in ("G8", "G9"):
        print(f"[{group}]")
        for rk, trs in flip_points[group].items():
            print(f"  {rk}: {trs}")

    print("\n=== 3. COMPONENT DECOMPOSITION (9 paired seeds) ===")
    for name in (
        "G5_vanilla_no_rollback",
        "G5_plus_VersionTree",
        "G6_ASHA_plus_VersionTree",
        "G8_OptionASHA_lambda1_0.5",
        "G8_OptionASHA_lambda1_0.2",
        "G4_free_peer_review",
    ):
        d = decomposition[name]
        print(
            f"  {name:28s} | steps={d['steps']:4d} | mean={d['mean_test_loss']:.6f} +/- {d['sd_test_loss']:.6f} "
            f"| vs Muon={d['delta_vs_muon']:+.6f} (p={d['p_vs_muon']:.4f}) | vs G5={d['delta_vs_g5']:+.6f} (p={d['p_vs_g5']:.4f})"
        )

    print("\n=== 4. INCREMENTAL NET CONTRIBUTIONS ===")
    for k, v in decomposition["incremental_deltas"].items():
        print(f"  {k:32s}: delta={v['delta_test_loss']:+.6f}, p={v['p_value']:.6f}, compute={v['compute_change_pct']:+.2f}%")

    print("\n=== 5. G5 + VersionTree PER EPISODE ===")
    for ep in g5_vt_episodes:
        print(f"  {ep}")

    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
