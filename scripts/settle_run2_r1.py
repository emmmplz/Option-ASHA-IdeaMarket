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


def run_option_market(players, blind_map, critics_list, initial_capitals_map):
    total_pool = sum(initial_capitals_map.values())
    b_liq = 0.20 * total_pool
    mkt = LMSRMarket(players, liquidity_b=b_liq)
    ledger = PersistentCriticLedger(
        roles=[c["role"] for c in critics_list],
        initial_capital=100.0,
        min_floor=20.0,
    )
    for idx, c in enumerate(critics_list):
        cid = f"critic_{idx:02d}"
        ledger.accounts[cid].capital = float(initial_capitals_map[cid])

    for idx, c in enumerate(critics_list):
        cid = f"critic_{idx:02d}"
        acc = ledger.accounts[cid]
        for blind_id, q_prob in c["subjective_probs"].items():
            pid = blind_map[blind_id]
            p_now = mkt.prices()[pid]
            stake = fractional_kelly_stake(q_prob, p_now, acc.capital, alpha=0.25)
            if stake > 0.1:
                shares = mkt.buy_with_cash(pid, stake, trader_id=cid)
                acc.capital -= stake
                acc.holdings[pid] = acc.holdings.get(pid, 0.0) + shares

    prices = {k: round(v, 5) for k, v in mkt.prices().items()}
    return mkt, ledger, prices, round(b_liq, 4)


def main():
    run_dir = ROOT / "results" / "run2"
    run1_summary = json.loads((ROOT / "results" / "run1" / "run1_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "r1_proposals_meta.json").read_text(encoding="utf-8"))
    critics_data = json.loads((run_dir / "r1_critics.json").read_text(encoding="utf-8"))
    eval_data = json.loads((run_dir / "eval_r1.json").read_text(encoding="utf-8"))

    blind_map = meta["blind_map"]
    inv_map = {v: k for k, v in blind_map.items()}
    players = sorted(meta["proposals"].keys())
    critics_list = critics_data["critics"]

    # Empirical r1 losses and smoke-gate status by player
    val_losses = {}
    ok_map = {}
    for row in eval_data["results"]:
        pid = row["player_id"]
        val_losses[pid] = float(row["val_loss_mean"])
        ok_map[pid] = bool(row.get("ok", True)) and (float(row["val_loss_mean"]) < 50.0)

    valid_players = [pid for pid in players if ok_map.get(pid, False)]
    failed_players = [pid for pid in players if not ok_map.get(pid, False)]
    valid_val_losses = {pid: val_losses[pid] for pid in valid_players}

    # 1. G5 Vanilla IdeaMarket: LMSR using vanilla_bets (ex-ante, no smoke gate)
    n_critics = len(critics_list)
    b_liq_fresh = 0.20 * (100.0 * n_critics)
    vanilla_mkt = LMSRMarket(players, liquidity_b=b_liq_fresh)
    for c in critics_list:
        for blind_id, bet in c["vanilla_bets"].items():
            pid = blind_map[blind_id]
            vanilla_mkt.buy_with_cash(pid, min(25.0, float(bet)), trader_id=c["critic_id"])
    vanilla_prices = {k: round(v, 5) for k, v in vanilla_mkt.prices().items()}

    # 2. G8 Option-ASHA Full (fresh 100.0 capital per critic)
    fresh_caps = {f"critic_{i:02d}": 100.0 for i in range(n_critics)}
    _, g8_ledger, g8_prices, g8_b = run_option_market(players, blind_map, critics_list, fresh_caps)

    # 3. G9 Persistent-Capital Option-ASHA (carrying Run-1 post-episode capitals, floor 20.0)
    run1_caps = run1_summary["market_calibration"]["critic_capitals_after_run1"]
    g9_init_caps = {
        f"critic_{i:02d}": max(20.0, float(run1_caps[f"critic_{i:02d}"]))
        for i in range(n_critics)
    }
    _, g9_ledger, g9_prices, g9_b = run_option_market(players, blind_map, critics_list, g9_init_caps)

    # 4. ASHA promotions to r2=800 (strictly gated on ok_map == True!)
    valid_g8_prices = {pid: g8_prices[pid] for pid in valid_players}
    valid_g9_prices = {pid: g9_prices[pid] for pid in valid_players}

    comp_g6 = compute_composite_scores(valid_val_losses, valid_g8_prices, lambda_k=0.0)
    comp_g8 = compute_composite_scores(valid_val_losses, valid_g8_prices, lambda_k=0.5)
    comp_g9 = compute_composite_scores(valid_val_losses, valid_g9_prices, lambda_k=0.5)

    promo_g6 = select_asha_promotions(comp_g6, eta=2, min_promote=2)
    promo_g8 = select_asha_promotions(comp_g8, eta=2, min_promote=2)
    promo_g9 = select_asha_promotions(comp_g9, eta=2, min_promote=2)

    # 5. Aggregate critiques & avg scores per player
    critiques_by_player = {pid: [] for pid in players}
    avg_scores_by_player = {pid: 0.0 for pid in players}
    for pid in players:
        bid = inv_map[pid]
        sc = []
        for c in critics_list:
            sc.append(c["scores"][bid])
            critiques_by_player[pid].append(f"[{c['role']}] {c['critiques'][bid]}")
        avg_scores_by_player[pid] = round(sum(sc) / len(sc), 2)

    settlement = {
        "run_id": "run2",
        "round": 1,
        "r1_val_losses": val_losses,
        "r1_smoke_gate_ok": ok_map,
        "failed_smoke_gate": failed_players,
        "avg_critic_scores": avg_scores_by_player,
        "g5_vanilla_prices": vanilla_prices,
        "g8_option_prices": g8_prices,
        "g8_liquidity_b": g8_b,
        "g9_initial_capitals": g9_init_caps,
        "g9_option_prices": g9_prices,
        "g9_liquidity_b": g9_b,
        "g6_asha_only_scores": {k: round(v, 4) for k, v in comp_g6.items()},
        "g6_promoted_to_r2": promo_g6,
        "g8_option_asha_scores": {k: round(v, 4) for k, v in comp_g8.items()},
        "g8_promoted_to_r2": promo_g8,
        "g9_option_asha_scores": {k: round(v, 4) for k, v in comp_g9.items()},
        "g9_promoted_to_r2": promo_g9,
        "critiques_by_player": critiques_by_player,
        "g8_critic_capitals_after_r1_trades": {
            cid: round(acc.capital, 2) for cid, acc in g8_ledger.accounts.items()
        },
        "g8_critic_holdings": {
            cid: {k: round(v, 4) for k, v in acc.holdings.items()}
            for cid, acc in g8_ledger.accounts.items()
        },
        "g9_critic_capitals_after_r1_trades": {
            cid: round(acc.capital, 2) for cid, acc in g9_ledger.accounts.items()
        },
        "g9_critic_holdings": {
            cid: {k: round(v, 4) for k, v in acc.holdings.items()}
            for cid, acc in g9_ledger.accounts.items()
        },
    }
    out_path = run_dir / "r1_settlement.json"
    out_path.write_text(json.dumps(settlement, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Run 2 Round 1 settlement to {out_path}")
    print("r1_val_losses:", val_losses)
    print("failed_smoke_gate:", failed_players)
    print("g5_vanilla_prices:", vanilla_prices)
    print("g8_option_prices:", g8_prices)
    print("g9_option_prices:", g9_prices)
    print("g6_promoted_to_r2:", promo_g6)
    print("g8_promoted_to_r2:", promo_g8)
    print("g9_promoted_to_r2:", promo_g9)


if __name__ == "__main__":
    main()
