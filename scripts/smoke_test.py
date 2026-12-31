import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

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
from ideamarket_v2.sandbox.runner import run_candidate_in_sandbox
from ideamarket_v2.scheduler.bridge import (
    VersionTree,
    compute_composite_scores,
    select_asha_promotions,
)


def main():
    # 1. LMSR buy + abandonment sell + Kelly + Convex option
    mkt = LMSRMarket(["p0", "p1", "p2", "p3", "p4"], liquidity_b=160.0)
    p0_init = mkt.prices()["p0"]
    stake = fractional_kelly_stake(subjective_prob=0.55, market_price=p0_init, capital=100.0, alpha=0.25)
    shares = mkt.buy_with_cash("p0", stake, trader_id="critic_00")
    p0_after = mkt.prices()["p0"]
    assert p0_after > p0_init and shares > 0
    proceeds = mkt.sell_shares("p0", shares * 0.5, trader_id="critic_00")
    assert proceeds > 0
    payoff = convex_option_payoff(promoted=True, loss_candidate=1.10, loss_muon_baseline=1.13, rung_loss_std=0.02, gamma=1.0)
    assert payoff > 2.0

    # 2. Persistent critic ledger
    ledger = PersistentCriticLedger(["novelty", "high_variance_vc"], initial_capital=100.0, min_floor=20.0)
    ledger.accounts["critic_00"].holdings["p0"] = shares * 0.5
    payouts = ledger.settle_rung_options({"p0": payoff})
    assert payouts["critic_00"] > 0

    # 3. VersionTree monotonic rollback + ASHA promotion
    vt = VersionTree("p0", tolerance=0.005)
    ok1, msg1 = vt.register_submission("v1", "code1", "init", rung_idx=1, val_loss=1.20, passed_r0=True)
    ok2, msg2 = vt.register_submission("v2", "code2", "worse", rung_idx=1, val_loss=1.25, passed_r0=True)
    assert ok1 and not ok2 and vt.rollbacks == 1 and vt.active_version_id == "v1"

    comp = compute_composite_scores(
        val_losses={"p0": 1.15, "p1": 1.20, "p2": 1.25, "p3": 1.30, "p4": 1.35},
        market_values={"p0": 0.35, "p1": 0.25, "p2": 0.20, "p3": 0.12, "p4": 0.08},
        lambda_k=0.5,
    )
    promoted = select_asha_promotions(comp, eta=2)
    assert len(promoted) == 2 and "p0" in promoted

    # 4. Isolated subprocess sandbox smoke test (r0 = 50 steps)
    sample_code = (
        "import torch\n"
        "def build_optimizer(model):\n"
        "    return torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)\n"
    )
    sbx = run_candidate_in_sandbox(sample_code, steps=50, seed=42, repo_root=str(ROOT))
    assert sbx["ok"], f"Sandbox failed: {sbx}"
    print("ALL_SMOKE_TESTS_PASSED")
    print(f"LMSR p0: {p0_init:.3f} -> {p0_after:.3f} | Kelly stake: {stake:.2f} | Payoff: {payoff:.2f}")
    print(f"Sandbox r0=50 ({sbx['device']}): val_loss={sbx['val_loss']:.5f}, elapsed={sbx['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
