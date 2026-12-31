import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ideamarket_v2.market.lmsr import (
    LMSRMarket,
    PersistentCriticLedger,
    convex_option_payoff,
    fractional_kelly_stake,
)
from ideamarket_v2.scheduler.bridge import (
    VersionTree,
    compute_composite_scores,
    select_asha_promotions,
)

MUON_R2_VAL_LOSS = 0.714781


def main():
    run_dir = ROOT / "results" / "run1"
    r1_settle = json.loads((run_dir / "r1_settlement.json").read_text(encoding="utf-8"))
    r1_eval = json.loads((run_dir / "eval_r1.json").read_text(encoding="utf-8"))
    r2_meta = json.loads((run_dir / "r2_proposals_meta.json").read_text(encoding="utf-8"))
    r2_critics = json.loads((run_dir / "r2_critics.json").read_text(encoding="utf-8"))
    r2_eval = json.loads((run_dir / "eval_r2.json").read_text(encoding="utf-8"))

    blind_map = r2_meta["blind_map"]  # Idea_R2_X -> player_k
    inv_map = {v: k for k, v in blind_map.items()}
    players = sorted(r2_meta["proposals"].keys())

    # Index eval_r1 and eval_r2 results
    r1_v1_loss = {r["player_id"]: float(r["val_loss_mean"]) for r in r1_eval["results"]}
    r1_v1_ok = {r["player_id"]: bool(r["ok"]) for r in r1_eval["results"]}

    r2_by_cid = {r["candidate_id"]: r for r in r2_eval["results"]}

    # 1. VersionTree Monotonic Rollback Check at r1=200 (tolerance delta=0.005)
    version_tree_report = {}
    v2_r1_losses = {}
    v2_r2_losses = {}
    effective_r2_losses_rollback = {}
    needs_extra_v1_r2 = []

    for pid in players:
        vt = VersionTree(player_id=pid, tolerance=0.005)
        vt.register_submission(
            version_id="v1",
            code="",
            summary="r1",
            rung_idx=1,
            val_loss=r1_v1_loss[pid],
            passed_r0=r1_v1_ok[pid],
        )
        v2_r1_row = r2_by_cid[f"{pid}_v2_r1"]
        v2_r2_row = r2_by_cid[f"{pid}_v2_r2"]
        v2_r1_loss = float(v2_r1_row["val_loss_mean"])
        v2_r2_loss = float(v2_r2_row["val_loss_mean"])
        v2_r1_losses[pid] = v2_r1_loss
        v2_r2_losses[pid] = v2_r2_loss

        accepted, reason = vt.register_submission(
            version_id="v2",
            code="",
            summary=r2_meta["proposals"][pid]["title"],
            rung_idx=1,
            val_loss=v2_r1_loss,
            passed_r0=bool(v2_r1_row["ok"]),
        )
        rolled_back = not accepted
        active_ver = vt.active_version_id

        # Determine effective r2 loss under VersionTree rollback
        v1_r2_key = f"{pid}_v1_r2"
        if rolled_back and v1_r2_key in r2_by_cid:
            eff_r2 = float(r2_by_cid[v1_r2_key]["val_loss_mean"])
        elif rolled_back:
            eff_r2 = v2_r2_loss
            needs_extra_v1_r2.append(pid)
        else:
            eff_r2 = v2_r2_loss
        effective_r2_losses_rollback[pid] = eff_r2

        version_tree_report[pid] = {
            "v1_r1_loss": round(r1_v1_loss[pid], 6),
            "v2_r1_loss": round(v2_r1_loss, 6),
            "r1_delta": round(v2_r1_loss - r1_v1_loss[pid], 6),
            "accepted_v2": accepted,
            "rolled_back_to_v1": rolled_back,
            "active_version": active_ver,
            "reason": reason,
            "v2_r2_loss": round(v2_r2_loss, 6),
            "effective_r2_loss_with_rollback": round(eff_r2, 6),
        }

    # 2. Rebuild G8 Option-ASHA LMSR & Critic Ledger from Round 1 state, then apply Round 2 Abandonment + Kelly buys
    n_critics = len(r2_critics["critics"])
    b_liq = 0.20 * (100.0 * n_critics)
    option_mkt = LMSRMarket(players, liquidity_b=b_liq)

    # Restore R1 market quantities approximately via R1 holdings
    ledger = PersistentCriticLedger(
        roles=[c["role"] for c in r2_critics["critics"]],
        initial_capital=100.0,
        min_floor=20.0,
    )
    for cid, cap in r1_settle["g8_critic_capitals_after_r1_trades"].items():
        ledger.accounts[cid].capital = float(cap)
    for cid, holds in r1_settle["g8_critic_holdings"].items():
        ledger.accounts[cid].holdings = {k: float(v) for k, v in holds.items()}
        for pid, sh in holds.items():
            option_mkt.q[pid] += float(sh)

    abandonment_events = []
    # Step 2a: Execute Abandonment Option (sell_shares) for critics who flagged action == "abandon"
    for c in r2_critics["critics"]:
        cid = c["critic_id"]
        acc = ledger.accounts[cid]
        for bid, rev in c["reviews"].items():
            pid = blind_map[bid]
            if rev["action"] == "abandon" and acc.holdings.get(pid, 0.0) > 1e-6:
                sh = acc.holdings.pop(pid)
                proceeds = option_mkt.sell_shares(pid, sh, trader_id=cid)
                acc.capital += proceeds
                abandonment_events.append(
                    {"critic_id": cid, "player_id": pid, "shares_sold": round(sh, 4), "proceeds": round(proceeds, 4)}
                )

    # Step 2b: Round 2 Fractional Kelly buys (alpha=0.25) using ex-ante beat_muon_r2_prob
    for c in r2_critics["critics"]:
        cid = c["critic_id"]
        acc = ledger.accounts[cid]
        for bid, rev in c["reviews"].items():
            pid = blind_map[bid]
            if rev["action"] == "buy":
                q_prob = float(rev["beat_muon_r2_prob"])
                p_now = option_mkt.prices()[pid]
                stake = fractional_kelly_stake(q_prob, p_now, acc.capital, alpha=0.25)
                if stake > 0.1:
                    shares = option_mkt.buy_with_cash(pid, stake, trader_id=cid)
                    acc.capital -= stake
                    acc.holdings[pid] = acc.holdings.get(pid, 0.0) + shares

    r2_option_prices = {k: round(v, 5) for k, v in option_mkt.prices().items()}

    # 3. G5 Vanilla IdeaMarket R2 prices (using R2 scores as proportional bets)
    vanilla_mkt = LMSRMarket(players, liquidity_b=b_liq)
    for c in r2_critics["critics"]:
        total_sc = sum(float(rev["score"]) for rev in c["reviews"].values())
        for bid, rev in c["reviews"].items():
            pid = blind_map[bid]
            bet = 25.0 * (float(rev["score"]) / max(total_sc, 1e-6))
            vanilla_mkt.buy_with_cash(pid, bet, trader_id=c["critic_id"])
    r2_vanilla_prices = {k: round(v, 5) for k, v in vanilla_mkt.prices().items()}

    # 4. Aggregate R2 scores, ex-ante probs, and Brier score vs actual beating Muon at r2=800
    avg_r2_scores = {}
    avg_r2_probs = {}
    brier_terms = []
    critiques_by_player = {pid: [] for pid in players}

    for pid in players:
        bid = inv_map[pid]
        scs, probs = [], []
        actual_beat_muon = 1.0 if effective_r2_losses_rollback[pid] < MUON_R2_VAL_LOSS else 0.0
        for c in r2_critics["critics"]:
            rev = c["reviews"][bid]
            scs.append(float(rev["score"]))
            p_est = float(rev["beat_muon_r2_prob"])
            probs.append(p_est)
            brier_terms.append((p_est - actual_beat_muon) ** 2)
            critiques_by_player[pid].append(f"[{c['role']}] {rev['critique']}")
        avg_r2_scores[pid] = round(sum(scs) / len(scs), 2)
        avg_r2_probs[pid] = round(sum(probs) / len(probs), 4)

    r2_brier_score = round(sum(brier_terms) / len(brier_terms), 5)

    # 5. Promotions to r3=3200
    # G6 (ASHA Only): among R1-promoted players [player_1, player_2], lambda=0.0, top 1 promoted to r3
    g6_r1_promo = r1_settle["g6_promoted_to_r2"]
    g6_r2_losses = {pid: effective_r2_losses_rollback[pid] for pid in g6_r1_promo}
    comp_g6_r2 = compute_composite_scores(g6_r2_losses, r2_option_prices, lambda_k=0.0)
    promo_g6_r3 = select_asha_promotions(comp_g6_r2, eta=2, min_promote=1)

    # G8 (Option-ASHA Full): among R1-promoted players [player_1, player_0], lambda_2=0.2, top 1 promoted to r3
    g8_r1_promo = r1_settle["g8_promoted_to_r2"]
    g8_r2_losses = {pid: effective_r2_losses_rollback[pid] for pid in g8_r1_promo}
    comp_g8_r2 = compute_composite_scores(g8_r2_losses, r2_option_prices, lambda_k=0.2)
    promo_g8_r3 = select_asha_promotions(comp_g8_r2, eta=2, min_promote=1)

    # Full-field comparison (all 5 players)
    comp_all_g8 = compute_composite_scores(effective_r2_losses_rollback, r2_option_prices, lambda_k=0.2)
    best_g4_v2 = min(v2_r2_losses.items(), key=lambda kv: kv[1])[0]
    best_g5_v2 = max(r2_vanilla_prices.items(), key=lambda kv: kv[1])[0]

    # 6. Convex Call Option Settlement at r2=800
    loss_std = statistics.pstdev(list(effective_r2_losses_rollback.values()))
    unit_payoffs = {}
    for pid in players:
        promoted = pid in promo_g8_r3
        unit_payoffs[pid] = round(
            convex_option_payoff(
                promoted=promoted,
                loss_candidate=effective_r2_losses_rollback[pid],
                loss_muon_baseline=MUON_R2_VAL_LOSS,
                rung_loss_std=loss_std,
                gamma=1.0,
            ),
            4,
        )
    payouts = ledger.settle_rung_options(unit_payoffs)
    capitals_after_r2 = {cid: round(acc.capital, 2) for cid, acc in ledger.accounts.items()}

    settlement = {
        "run_id": "run1",
        "round": 2,
        "muon_r2_baseline": MUON_R2_VAL_LOSS,
        "version_tree_report": version_tree_report,
        "needs_extra_v1_r2_eval": needs_extra_v1_r2,
        "avg_r2_critic_scores": avg_r2_scores,
        "avg_r2_beat_muon_probs": avg_r2_probs,
        "r2_ex_ante_brier_score": r2_brier_score,
        "g5_r2_vanilla_prices": r2_vanilla_prices,
        "g8_r2_option_prices": r2_option_prices,
        "abandonment_events": abandonment_events,
        "g6_r1_promoted_pool": g6_r1_promo,
        "g6_r2_scores": {k: round(v, 4) for k, v in comp_g6_r2.items()},
        "g6_promoted_to_r3": promo_g6_r3,
        "g8_r1_promoted_pool": g8_r1_promo,
        "g8_r2_scores": {k: round(v, 4) for k, v in comp_g8_r2.items()},
        "g8_promoted_to_r3": promo_g8_r3,
        "g4_best_v2_no_rollback": best_g4_v2,
        "g5_top_priced_v2_no_rollback": best_g5_v2,
        "all_players_g8_scores": {k: round(v, 4) for k, v in comp_all_g8.items()},
        "r2_option_unit_payoffs": unit_payoffs,
        "r2_critic_payouts": payouts,
        "g8_critic_capitals_after_r2": capitals_after_r2,
        "critiques_by_player": critiques_by_player,
    }

    out_path = run_dir / "r2_settlement.json"
    out_path.write_text(json.dumps(settlement, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Round 2 settlement to {out_path}")
    print("VersionTree rollbacks:", {k: v["rolled_back_to_v1"] for k, v in version_tree_report.items()})
    print("G6 promoted to r3:", promo_g6_r3)
    print("G8 promoted to r3:", promo_g8_r3)
    print("R2 ex-ante Brier score:", r2_brier_score)
    print("Critic capitals after R2:", capitals_after_r2)


if __name__ == "__main__":
    main()
