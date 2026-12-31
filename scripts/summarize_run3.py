import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MUON_R3_VAL = 0.601248
MUON_TEST_MEAN = 0.631696
ADAMW_TEST_MEAN = 0.65628


def main():
    run_dir = ROOT / "results" / "run3"
    r2_settle = json.loads((run_dir / "r2_settlement.json").read_text(encoding="utf-8"))
    r3_eval = json.loads((run_dir / "eval_r3_heldout.json").read_text(encoding="utf-8"))

    by_cid = {r["candidate_id"]: r for r in r3_eval["results"]}

    def _stats(cid: str):
        row = by_cid[cid]
        vals = [r["val_loss"] for r in row["runs"]]
        tests = [r["test_loss"] for r in row["runs"] if r.get("test_loss") is not None]
        accs = [r["test_acc"] for r in row["runs"] if r.get("test_acc") is not None]
        return {
            "candidate_id": cid,
            "player_id": row["player_id"],
            "version_id": row["version_id"],
            "ok": row["ok"],
            "val_loss_mean": round(statistics.mean(vals), 6),
            "val_loss_std": round(statistics.pstdev(vals), 6),
            "test_loss_mean": round(statistics.mean(tests), 6) if tests else None,
            "test_loss_std": round(statistics.pstdev(tests), 6) if tests else None,
            "test_acc_mean": round(statistics.mean(accs), 6) if accs else None,
            "test_losses_per_seed": [round(x, 6) for x in tests],
            "total_elapsed_sec": row["total_elapsed_sec"],
        }

    p3_v1 = _stats("run3_player_3_v1_r3_g6_g8_g9")
    p4_v2 = _stats("run3_player_4_v2_r3_g4")
    p1_v2 = _stats("run3_player_1_v2_r3_g5")

    groups = {
        "G0_AdamW": {"test_loss_mean": ADAMW_TEST_MEAN, "search_steps": 0},
        "G0_Muon": {"test_loss_mean": MUON_TEST_MEAN, "val_loss_mean": MUON_R3_VAL, "search_steps": 0},
        "G4_free_peer_review": {
            "selected": "player_4_v2 (ChronoPolar v2, no rollback)",
            "search_steps": 8200,
            **p4_v2,
            "delta_vs_muon_test": round(p4_v2["test_loss_mean"] - MUON_TEST_MEAN, 6),
        },
        "G5_vanilla_ideamarket": {
            "selected": "player_1_v2 (LionPolar v2, no rollback)",
            "search_steps": 8200,
            **p1_v2,
            "delta_vs_muon_test": round(p1_v2["test_loss_mean"] - MUON_TEST_MEAN, 6),
        },
        "G6_asha_only": {
            "selected": "player_3_v1 (PolarBB v1, rescued by VersionTree rollback)",
            "search_steps": 6200,
            **p3_v1,
            "delta_vs_muon_test": round(p3_v1["test_loss_mean"] - MUON_TEST_MEAN, 6),
        },
        "G8_option_asha_full": {
            "selected": "player_3_v1 (PolarBB v1, rescued by VersionTree rollback)",
            "search_steps": 6200,
            **p3_v1,
            "delta_vs_muon_test": round(p3_v1["test_loss_mean"] - MUON_TEST_MEAN, 6),
        },
        "G9_persistent_3ep": {
            "selected": "player_3_v1 (PolarBB v1, rescued by VersionTree rollback)",
            "search_steps": 6200,
            **p3_v1,
            "delta_vs_muon_test": round(p3_v1["test_loss_mean"] - MUON_TEST_MEAN, 6),
        },
    }

    vt = r2_settle["version_tree_report"]
    n_revisions = len(vt)
    n_rollbacks = sum(1 for v in vt.values() if v["rolled_back_to_v1"])
    n_improved = sum(1 for v in vt.values() if v["r1_delta"] < 0)

    summary = {
        "run_id": "run3",
        "groups": groups,
        "h1_version_tree_stats": {
            "n_revisions": n_revisions,
            "n_rollbacks": n_rollbacks,
            "rollback_rate": round(n_rollbacks / n_revisions, 3),
            "raw_v2_improvement_rate": round(n_improved / n_revisions, 3),
            "monotonic_non_degradation_rate_with_vt": 1.0,
            "polarbb_r2_rollback_gain_val_loss": round(
                vt["player_3"]["v2_r2_loss"] - vt["player_3"]["effective_r2_loss_with_rollback"], 6
            ),
        },
        "market_calibration": {
            "r2_ex_ante_brier_score": r2_settle["r2_ex_ante_brier_score"],
            "g8_abandonment_events_count": len(r2_settle["g8_abandonment_events"]),
            "g9_abandonment_events_count": len(r2_settle["g9_abandonment_events"]),
            "g8_critic_capitals_after_run3": r2_settle["g8_critic_capitals_after_r2"],
            "g9_critic_capitals_after_run3": r2_settle["g9_critic_capitals_after_r2"],
        },
    }

    out_path = run_dir / "run3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Run 3 summary to {out_path}")
    for gname, gdata in groups.items():
        print(f"  {gname}: test_loss_mean={gdata.get('test_loss_mean')} | steps={gdata.get('search_steps')}")


if __name__ == "__main__":
    main()
