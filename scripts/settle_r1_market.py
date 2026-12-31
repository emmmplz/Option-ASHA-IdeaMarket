import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ideamarket_v2.market.lmsr import (
    LMSRMarket,
    PersistentCriticLedger,
    fractional_kelly_stake,
)
from ideamarket_v2.scheduler.bridge import (
    compute_composite_scores,
    select_asha_promotions,
)


def main():
    run_dir = ROOT / "results" / "run1"
    meta = json.loads((run_dir / "r1_proposals_meta.json").read_text(encoding="utf-8"))
    critics_data = json.loads((run_dir / "r1_critics.json").read_text(encoding="utf-8"))
    eval_data = json.loads((run_dir / "eval_r1.json").read_text(encoding="utf-8"))

    blind_map = meta["blind_map"]  # Idea_X -> player_k
    inv_map = {v: k for k, v in blind_map.items()}
    players = sorted(meta["proposals"].keys())

    # Empirical r1 losses by player
    val_losses = {}
    for row in eval_data["results"]:
        val_losses[row["player_id"]] = float(row["val_loss_mean"])

    # 1. G5 Vanilla IdeaMarket: LMSR using vanilla_bets
    n_critics = len(critics_data["critics"])
    b_liq = 0.20 * (100.0 * n_critics)
    vanilla_mkt = LMSRMarket(players, liquidity_b=b_liq)
    for c in critics_data["critics"]:
        for blind_id, bet in c["vanilla_bets"].items():
            pid = blind_map[blind_id]
            vanilla_mkt.buy_with_cash(pid, min(25.0, float(bet)), trader_id=c["critic_id"])
    vanilla_prices = {k: round(v, 5) for k, v in vanilla_mkt.prices().items()}

    # 2. G8 Option-ASHA Full: LMSR with Fractional Kelly sizing (alpha=0.25)
    option_mkt = LMSRMarket(players, liquidity_b=b_liq)
    ledger = PersistentCriticLedger(
        roles=[c["role"] for c in critics_data["critics"]],
        initial_capital=100.0,
        min_floor=20.0,
    )
    for idx, c in enumerate(critics_data["critics"]):
        cid = f"critic_{idx:02d}"
        acc = ledger.accounts[cid]
        for blind_id, q_prob in c["subjective_probs"].items():
            pid = blind_map[blind_id]
            p_now = option_mkt.prices()[pid]
            stake = fractional_kelly_stake(q_prob, p_now, acc.capital, alpha=0.25)
            if stake > 0.1:
                shares = option_mkt.buy_with_cash(pid, stake, trader_id=cid)
                acc.capital -= stake
                acc.holdings[pid] = acc.holdings.get(pid, 0.0) + shares
    option_prices = {k: round(v, 5) for k, v in option_mkt.prices().items()}

    # 3. G6 (ASHA Only, lambda=0) vs G8 (Option-ASHA, lambda_1=0.5) promotion to r2=800
    comp_g6 = compute_composite_scores(val_losses, option_prices, lambda_k=0.0)
    comp_g8 = compute_composite_scores(val_losses, option_prices, lambda_k=0.5)
    promo_g6 = select_asha_promotions(comp_g6, eta=2, min_promote=2)
    promo_g8 = select_asha_promotions(comp_g8, eta=2, min_promote=2)

    # 4. Aggregate critiques per player for G4 (Free Peer Review) & decoupled technical feedback
    critiques_by_player = {pid: [] for pid in players}
    avg_scores_by_player = {pid: 0.0 for pid in players}
    for pid in players:
        bid = inv_map[pid]
        sc = []
        for c in critics_data["critics"]:
            sc.append(c["scores"][bid])
            critiques_by_player[pid].append(f"[{c['role']}] {c['critiques'][bid]}")
        avg_scores_by_player[pid] = round(sum(sc) / len(sc), 2)

    settlement = {
        "run_id": "run1",
        "round": 1,
        "r1_val_losses": val_losses,
        "avg_critic_scores": avg_scores_by_player,
        "g5_vanilla_prices": vanilla_prices,
        "g8_option_prices": option_prices,
        "g6_asha_only_scores": {k: round(v, 4) for k, v in comp_g6.items()},
        "g6_promoted_to_r2": promo_g6,
        "g8_option_asha_scores": {k: round(v, 4) for k, v in comp_g8.items()},
        "g8_promoted_to_r2": promo_g8,
        "critiques_by_player": critiques_by_player,
        "g8_critic_capitals_after_r1_trades": {
            cid: round(acc.capital, 2) for cid, acc in ledger.accounts.items()
        },
        "g8_critic_holdings": {
            cid: {k: round(v, 4) for k, v in acc.holdings.items()}
            for cid, acc in ledger.accounts.items()
        },
    }
    out_path = run_dir / "r1_settlement.json"
    out_path.write_text(json.dumps(settlement, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Round 1 settlement to {out_path}")
    print("r1_val_losses:", val_losses)
    print("g5_vanilla_prices:", vanilla_prices)
    print("g8_option_prices:", option_prices)
    print("g6_promoted_to_r2:", promo_g6)
    print("g8_promoted_to_r2:", promo_g8)


if __name__ == "__main__":
    main()
