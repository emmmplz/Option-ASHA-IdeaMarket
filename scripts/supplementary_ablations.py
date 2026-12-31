"""
Supplementary Ablations & Validation Suite for Option-ASHA IdeaMarket v2 (Benchmark A)
Runs 5 zero-approximation offline ablations & validations on the 3-episode logs:
  A. lambda_2 sensitivity (r2 -> r3 decision weighting)
  B. Market Wildcard hybrid policies (Wildcard-2 @ 6200 steps, Wildcard-3 @ 7000 steps)
  C. Critic signal quality, rank correlations (Kendall tau / Spearman), & per-role Brier vs G9 capital
  D. VersionTree rollback tolerance delta sensitivity (delta in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05])
  E. Compute-efficiency & wall-clock verification
Saves JSON report to results/supplementary_ablations_report.json.
"""

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ideamarket_v2.scheduler.bridge import (
    compute_composite_scores,
    select_asha_promotions,
)

MUON_R2_VAL_LOSS = 0.714781
MUON_TEST_LOSS = 0.631696


def kendall_tau(x, y):
    """Kendall's tau-b for two equal-length lists."""
    n = len(x)
    conc = disc = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue
            elif abs(dx) < 1e-12:
                ties_x += 1
            elif abs(dy) < 1e-12:
                ties_y += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ties_x) * (conc + disc + ties_y))
    return (conc - disc) / denom if denom > 0 else 0.0


def exact_paired_sign_flip_pvalue(diffs):
    n = len(diffs)
    obs = abs(sum(diffs))
    extreme = 0
    for mask in range(1 << n):
        s = sum(diffs[i] if (mask & (1 << i)) else -diffs[i] for i in range(n))
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return extreme / (1 << n)


def load_run(run_idx):
    run_dir = ROOT / "results" / f"run{run_idx}"
    r1_settle = json.loads((run_dir / "r1_settlement.json").read_text(encoding="utf-8"))
    r2_settle = json.loads((run_dir / "r2_settlement.json").read_text(encoding="utf-8"))
    r1_eval = json.loads((run_dir / "eval_r1.json").read_text(encoding="utf-8"))
    r2_eval = json.loads((run_dir / "eval_r2.json").read_text(encoding="utf-8"))
    r3_eval = json.loads((run_dir / "eval_r3_heldout.json").read_text(encoding="utf-8"))
    r2_critics = json.loads((run_dir / "r2_critics.json").read_text(encoding="utf-8"))
    r2_meta = json.loads((run_dir / "r2_proposals_meta.json").read_text(encoding="utf-8"))

    ok_map = {
        r["player_id"]: bool(r.get("ok", True)) and float(r["val_loss_mean"]) < 50.0
        for r in r1_eval["results"]
    }
    r1_losses = {
        pid: float(v) for pid, v in r1_settle["r1_val_losses"].items() if ok_map.get(pid, False)
    }
    g8_r1_prices = {
        pid: float(v) for pid, v in r1_settle["g8_option_prices"].items() if pid in r1_losses
    }
    g9_r1_prices = {
        pid: float(v)
        for pid, v in r1_settle.get("g9_option_prices", r1_settle["g8_option_prices"]).items()
        if pid in r1_losses
    }
    g5_r1_prices = {
        pid: float(v) for pid, v in r1_settle["g5_vanilla_prices"].items() if pid in r1_losses
    }
    avg_r1_scores = {
        pid: float(v) for pid, v in r1_settle["avg_critic_scores"].items() if pid in r1_losses
    }

    vt = r2_settle["version_tree_report"]
    eff_r2 = {pid: float(info["effective_r2_loss_with_rollback"]) for pid, info in vt.items()}
    active_ver = {pid: info["active_version"] for pid, info in vt.items()}
    g8_r2_prices = {pid: float(v) for pid, v in r2_settle["g8_r2_option_prices"].items()}
    g9_r2_prices = {
        pid: float(v)
        for pid, v in r2_settle.get("g9_r2_option_prices", r2_settle["g8_r2_option_prices"]).items()
    }

    heldout = {}
    for row in r3_eval["results"]:
        heldout[(row["player_id"], row["version_id"])] = {
            "test_loss_mean": float(row["test_loss_mean"]),
            "seeds": [float(x["test_loss"]) for x in row["runs"]],
            "elapsed_sec": [float(x["elapsed_sec"]) for x in row["runs"]],
        }

    return {
        "run_idx": run_idx,
        "r1_losses": r1_losses,
        "g8_r1_prices": g8_r1_prices,
        "g9_r1_prices": g9_r1_prices,
        "g5_r1_prices": g5_r1_prices,
        "avg_r1_scores": avg_r1_scores,
        "vt": vt,
        "eff_r2": eff_r2,
        "active_ver": active_ver,
        "g8_r2_prices": g8_r2_prices,
        "g9_r2_prices": g9_r2_prices,
        "heldout": heldout,
        "r2_critics": r2_critics,
        "r2_meta": r2_meta,
        "r2_settle": r2_settle,
    }


def main():
    runs = [load_run(i) for i in (1, 2, 3)]
    p1 = json.loads((ROOT / "results" / "phase1_report.json").read_text(encoding="utf-8"))
    muon_key = next(k for k in p1["baselines"] if "Muon" in k)
    muon_3seeds = [float(r["test_loss"]) for r in p1["baselines"][muon_key]["runs"]]
    muon_9seeds = muon_3seeds * 3
    muon_elapsed_mean = statistics.mean(float(r["elapsed_sec"]) for r in p1["baselines"][muon_key]["runs"])

    p5 = json.loads((ROOT / "results" / "phase5_final_report.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # A. lambda_2 Sensitivity (fixing lambda_1 = 0.5 for G8/G9)
    # ------------------------------------------------------------------
    lam2_results = {}
    for lam2 in [0.0, 0.2, 0.5, 1.0]:
        ep_out = []
        seeds = []
        all_ok = True
        for rd in runs:
            comp_r1 = compute_composite_scores(rd["r1_losses"], rd["g9_r1_prices"], lambda_k=0.5)
            promo_r2 = select_asha_promotions(comp_r1, eta=2, min_promote=2)
            pool_r2 = {pid: rd["eff_r2"][pid] for pid in promo_r2}
            comp_r2 = compute_composite_scores(pool_r2, rd["g9_r2_prices"], lambda_k=lam2)
            win_pid = select_asha_promotions(comp_r2, eta=2, min_promote=1)[0]
            win_ver = rd["active_ver"][win_pid]
            ho = rd["heldout"].get((win_pid, win_ver))
            if ho:
                seeds.extend(ho["seeds"])
            else:
                all_ok = False
            ep_out.append({
                "ep": rd["run_idx"],
                "promo_r2": promo_r2,
                "winner": f"{win_pid}_{win_ver}",
                "r2_val_losses_in_pool": {p: round(rd["eff_r2"][p], 6) for p in promo_r2},
                "test_loss_mean": round(ho["test_loss_mean"], 6) if ho else None,
            })
        lam2_results[f"{lam2:.1f}"] = {
            "episodes": ep_out,
            "mean_test_loss": round(statistics.mean(seeds), 6) if all_ok else None,
            "sd_test_loss": round(statistics.stdev(seeds), 6) if all_ok else None,
            "p_vs_muon": round(exact_paired_sign_flip_pvalue([a - b for a, b in zip(seeds, muon_9seeds)]), 6) if all_ok else None,
        }

    # ------------------------------------------------------------------
    # B. Market Wildcard Hybrid Policies
    #    B1: Wildcard-2 (6200 steps): ASHA Top-1 + Highest G9-priced remaining -> pure empirical at r2
    #    B2: Wildcard-3 (7000 steps, -14.6% vs G4/G5): ASHA Top-2 + Highest G9-priced remaining -> pure empirical at r2
    # ------------------------------------------------------------------
    wildcard_results = {}
    for policy_name, k_asha, k_wild, steps in [
        ("Wildcard2_ASHA1_plus_Mkt1", 1, 1, 6200),
        ("Wildcard3_ASHA2_plus_Mkt1", 2, 1, 7000),
    ]:
        ep_out = []
        seeds = []
        all_ok = True
        for rd in runs:
            sorted_emp = sorted(rd["r1_losses"].keys(), key=lambda p: rd["r1_losses"][p])
            asha_picks = sorted_emp[:k_asha]
            rem = [p for p in rd["r1_losses"].keys() if p not in asha_picks]
            mkt_picks = sorted(rem, key=lambda p: rd["g9_r1_prices"][p], reverse=True)[:k_wild]
            pool = asha_picks + mkt_picks
            # Pure empirical selection at r2 (using VersionTree effective r2 loss)
            win_pid = min(pool, key=lambda p: rd["eff_r2"][p])
            win_ver = rd["active_ver"][win_pid]
            ho = rd["heldout"].get((win_pid, win_ver))
            if ho:
                seeds.extend(ho["seeds"])
            else:
                all_ok = False
            ep_out.append({
                "ep": rd["run_idx"],
                "asha_picks": asha_picks,
                "mkt_wildcard": mkt_picks,
                "pool": pool,
                "winner": f"{win_pid}_{win_ver}",
                "r2_val_loss": round(rd["eff_r2"][win_pid], 6),
                "test_loss_mean": round(ho["test_loss_mean"], 6) if ho else None,
            })
        wildcard_results[policy_name] = {
            "steps": steps,
            "compute_savings_vs_g4_pct": round((1 - steps / 8200) * 100, 2),
            "episodes": ep_out,
            "all_heldout_evaluated": all_ok,
            "mean_test_loss": round(statistics.mean(seeds), 6) if all_ok else None,
            "sd_test_loss": round(statistics.stdev(seeds), 6) if all_ok else None,
            "delta_vs_muon": round(statistics.mean(seeds) - MUON_TEST_LOSS, 6) if all_ok else None,
            "p_vs_muon": round(exact_paired_sign_flip_pvalue([a - b for a, b in zip(seeds, muon_9seeds)]), 6) if all_ok else None,
        }

    # ------------------------------------------------------------------
    # C. Critic Signal Quality & Role Attribution (Kendall tau & Per-Critic Brier vs G9 Capital)
    # ------------------------------------------------------------------
    rank_corrs = {"r1_emp_vs_r2": [], "r1_g5_vs_r2": [], "r1_g8_vs_r2": [], "r1_g9_vs_r2": [], "r1_score_vs_r2": []}
    critic_brier_acc = {}
    critic_roles = {}

    for rd in runs:
        pids = sorted(rd["r1_losses"].keys())
        # Lower loss is better -> negate losses so higher = better for all signals
        y_r2_good = [-rd["eff_r2"][p] for p in pids]
        x_r1_emp = [-rd["r1_losses"][p] for p in pids]
        x_g5 = [rd["g5_r1_prices"][p] for p in pids]
        x_g8 = [rd["g8_r1_prices"][p] for p in pids]
        x_g9 = [rd["g9_r1_prices"][p] for p in pids]
        x_sc = [rd["avg_r1_scores"][p] for p in pids]

        rank_corrs["r1_emp_vs_r2"].append(round(kendall_tau(x_r1_emp, y_r2_good), 4))
        rank_corrs["r1_g5_vs_r2"].append(round(kendall_tau(x_g5, y_r2_good), 4))
        rank_corrs["r1_g8_vs_r2"].append(round(kendall_tau(x_g8, y_r2_good), 4))
        rank_corrs["r1_g9_vs_r2"].append(round(kendall_tau(x_g9, y_r2_good), 4))
        rank_corrs["r1_score_vs_r2"].append(round(kendall_tau(x_sc, y_r2_good), 4))

        # Per-critic ex-ante Brier score at r2
        blind_map = rd["r2_meta"]["blind_map"]
        for c in rd["r2_critics"]["critics"]:
            cid = c["critic_id"]
            critic_roles[cid] = c["role"]
            critic_brier_acc.setdefault(cid, [])
            if "reviews" in c:
                for bid, rev in c["reviews"].items():
                    pid = blind_map[bid]
                    actual = 1.0 if rd["eff_r2"][pid] < MUON_R2_VAL_LOSS else 0.0
                    p_est = float(rev["beat_muon_r2_prob"])
                    critic_brier_acc[cid].append((p_est - actual) ** 2)
            elif "subjective_probs" in c:
                for bid, p_val in c["subjective_probs"].items():
                    pid = blind_map[bid]
                    actual = 1.0 if rd["eff_r2"][pid] < MUON_R2_VAL_LOSS else 0.0
                    p_est = float(p_val)
                    critic_brier_acc[cid].append((p_est - actual) ** 2)

    r3_sum = json.loads((ROOT / "results" / "run3" / "run3_summary.json").read_text(encoding="utf-8"))
    final_g9_caps = r3_sum["market_calibration"]["g9_critic_capitals_after_run3"]
    per_critic_summary = []
    for cid in sorted(critic_brier_acc.keys()):
        brier_mean = statistics.mean(critic_brier_acc[cid])
        per_critic_summary.append({
            "critic_id": cid,
            "role": critic_roles[cid],
            "mean_brier_15preds": round(brier_mean, 5),
            "final_g9_capital": round(float(final_g9_caps[cid]), 2),
        })
    brier_vs_cap_tau = round(
        kendall_tau(
            [-x["mean_brier_15preds"] for x in per_critic_summary],
            [x["final_g9_capital"] for x in per_critic_summary],
        ),
        4,
    )

    # ------------------------------------------------------------------
    # D. VersionTree Tolerance delta Sensitivity
    # ------------------------------------------------------------------
    delta_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
    vt_delta_results = {}
    for delta in delta_grid:
        total_revs = 0
        rollbacks = 0
        winners_rescued = 0
        ep_details = []
        # The 3 G8/G9 winners are Ep1: player_1, Ep2: player_4, Ep3: player_3
        winner_pids = {1: "player_1", 2: "player_4", 3: "player_3"}
        for rd in runs:
            ep_rb = []
            for pid, info in sorted(rd["vt"].items()):
                total_revs += 1
                v1_l = float(info["v1_r1_loss"])
                v2_l = float(info["v2_r1_loss"])
                rb = (v2_l > v1_l + delta)
                if rb:
                    rollbacks += 1
                    ep_rb.append(pid)
                if pid == winner_pids[rd["run_idx"]] and rb:
                    winners_rescued += 1
            ep_details.append({"ep": rd["run_idx"], "rolled_back_players": ep_rb})
        vt_delta_results[f"{delta:.3f}"] = {
            "delta": delta,
            "rollback_count": rollbacks,
            "rollback_rate_pct": round(rollbacks / total_revs * 100, 2),
            "g8_g9_winners_rescued_of_3": winners_rescued,
            "episodes": ep_details,
        }

    # ------------------------------------------------------------------
    # E. Wall-Clock Cap Verification (1.5x Muon)
    # ------------------------------------------------------------------
    wallclock_check = {
        "muon_3200_mean_sec": round(muon_elapsed_mean, 2),
        "cap_1_5x_muon_sec": round(1.5 * muon_elapsed_mean, 2),
        "finalists": [],
    }
    for rd in runs:
        for (pid, ver), ho in sorted(rd["heldout"].items()):
            mean_sec = statistics.mean(ho["elapsed_sec"])
            ratio = mean_sec / muon_elapsed_mean
            wallclock_check["finalists"].append({
                "ep": rd["run_idx"],
                "candidate": f"{pid}_{ver}",
                "mean_sec": round(mean_sec, 2),
                "ratio_vs_muon": round(ratio, 3),
                "within_1_5x_cap": ratio <= 1.5,
            })

    report = {
        "A_lambda2_sensitivity": lam2_results,
        "B_wildcard_hybrid_policies": wildcard_results,
        "C_signal_quality_and_critic_attribution": {
            "rank_correlations_kendall_tau": {
                k: {"per_ep": v, "mean": round(statistics.mean(v), 4)}
                for k, v in rank_corrs.items()
            },
            "per_critic_brier_vs_g9_capital": per_critic_summary,
            "tau_better_calibration_vs_g9_capital": brier_vs_cap_tau,
        },
        "D_version_tree_delta_sensitivity": vt_delta_results,
        "E_wallclock_verification": wallclock_check,
    }

    out_path = ROOT / "results" / "supplementary_ablations_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary
    print("=== A. LAMBDA_2 SENSITIVITY (G9, lambda_1=0.5) ===")
    for k, v in lam2_results.items():
        eps = " | ".join(f"Ep{e['ep']}:{e['winner']}({e['test_loss_mean']})" for e in v["episodes"])
        print(f"  lambda_2={k}: mean={v['mean_test_loss']} +/- {v['sd_test_loss']} (p_vs_muon={v['p_vs_muon']}) || {eps}")

    print("\n=== B. MARKET WILDCARD HYBRID POLICIES ===")
    for k, v in wildcard_results.items():
        eps = " | ".join(f"Ep{e['ep']}:pool={e['pool']}->{e['winner']}({e['test_loss_mean']})" for e in v["episodes"])
        print(
            f"  {k} ({v['steps']} steps, -{v['compute_savings_vs_g4_pct']}%): "
            f"mean={v['mean_test_loss']} +/- {v['sd_test_loss']} (vs Muon={v['delta_vs_muon']}, p={v['p_vs_muon']}) || {eps}"
        )

    print("\n=== C. RANK CORRELATIONS (KENDALL TAU vs R2 EFFECTIVE LOSS) ===")
    for k, v in report["C_signal_quality_and_critic_attribution"]["rank_correlations_kendall_tau"].items():
        print(f"  {k:16s}: per_ep={v['per_ep']} | mean={v['mean']:+.4f}")

    print("\n=== C2. PER-CRITIC BRIER SCORE vs FINAL G9 CAPITAL ===")
    for x in per_critic_summary:
        print(f"  {x['critic_id']} ({x['role']:21s}): mean_brier={x['mean_brier_15preds']:.5f} | final_G9_capital={x['final_g9_capital']:.2f}")
    print(f"  Kendall tau(lower_Brier, higher_G9_capital) = {brier_vs_cap_tau:+.4f}")

    print("\n=== D. VERSION TREE TOLERANCE DELTA SENSITIVITY ===")
    for k, v in vt_delta_results.items():
        print(f"  delta={k}: rollbacks={v['rollback_count']}/15 ({v['rollback_rate_pct']}%) | G8/G9 winners rescued={v['g8_g9_winners_rescued_of_3']}/3")

    print("\n=== E. WALL-CLOCK VERIFICATION ===")
    print(f"  Muon 3200-step mean: {wallclock_check['muon_3200_mean_sec']}s (1.5x cap = {wallclock_check['cap_1_5x_muon_sec']}s)")
    for f in wallclock_check["finalists"]:
        print(f"  Ep{f['ep']} {f['candidate']:12s}: {f['mean_sec']}s ({f['ratio_vs_muon']}x Muon) | within_cap={f['within_1_5x_cap']}")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
