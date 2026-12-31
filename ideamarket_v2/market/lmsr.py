import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class LMSRMarket:
    """
    Logarithmic Market Scoring Rule (Hanson 2003) automated market maker.
    Supports buying shares with a fixed cash spend and selling shares (abandonment option).
    """

    def __init__(self, item_ids: List[str], liquidity_b: float):
        self.item_ids = list(item_ids)
        self.b = float(liquidity_b)
        self.q: Dict[str, float] = {iid: 0.0 for iid in self.item_ids}
        self.trade_log: List[Dict] = []

    def cost(self, q_map: Optional[Dict[str, float]] = None) -> float:
        qm = self.q if q_map is None else q_map
        vals = [v / self.b for v in qm.values()]
        m = max(vals)
        return self.b * (m + math.log(sum(math.exp(v - m) for v in vals)))

    def prices(self) -> Dict[str, float]:
        vals = {k: v / self.b for k, v in self.q.items()}
        m = max(vals.values())
        exps = {k: math.exp(v - m) for k, v in vals.items()}
        s = sum(exps.values())
        return {k: exps[k] / s for k in self.item_ids}

    def buy_with_cash(self, item_id: str, cash_spend: float, trader_id: str = "") -> float:
        """
        Compute exact delta_q such that C(q + delta_q * e_i) - C(q) = cash_spend.
        Returns shares acquired.
        """
        if cash_spend <= 0.0:
            return 0.0
        # Let S_other = sum_{j != i} exp(q_j / b), E_i = exp(q_i / b).
        # Target: b * ln(S_other + E_i * exp(dq / b)) - b * ln(S_other + E_i) = cash_spend
        # => S_other + E_i * exp(dq / b) = (S_other + E_i) * exp(cash_spend / b)
        # => exp(dq / b) = ((S_other + E_i) * exp(cash_spend / b) - S_other) / E_i
        #                = (1/p_i) * exp(cash_spend / b) - (1 - p_i)/p_i
        p_i = self.prices()[item_id]
        ratio = (math.exp(cash_spend / self.b) - (1.0 - p_i)) / max(p_i, 1e-12)
        if ratio <= 0.0:
            return 0.0
        delta_q = self.b * math.log(ratio)
        self.q[item_id] += delta_q
        self.trade_log.append(
            {
                "action": "buy",
                "trader_id": trader_id,
                "item_id": item_id,
                "cash": round(cash_spend, 6),
                "shares": round(delta_q, 6),
                "price_after": round(self.prices()[item_id], 6),
            }
        )
        return delta_q

    def sell_shares(self, item_id: str, shares: float, trader_id: str = "") -> float:
        """
        Abandonment / early stop-loss option: sell `shares` back to the LMSR at current market price.
        Returns cash proceeds received (>= 0).
        """
        if shares <= 0.0:
            return 0.0
        c_before = self.cost()
        self.q[item_id] -= shares
        c_after = self.cost()
        proceeds = max(0.0, c_before - c_after)
        self.trade_log.append(
            {
                "action": "sell",
                "trader_id": trader_id,
                "item_id": item_id,
                "cash": round(proceeds, 6),
                "shares": round(shares, 6),
                "price_after": round(self.prices()[item_id], 6),
            }
        )
        return proceeds


def fractional_kelly_stake(
    subjective_prob: float,
    market_price: float,
    capital: float,
    alpha: float = 0.25,
) -> float:
    """
    Fractional Kelly sizing: f* = alpha * max(0, (q - p) / (1 - p)), stake <= f* * W_c.
    """
    q = max(0.0, min(0.999, float(subjective_prob)))
    p = max(0.001, min(0.999, float(market_price)))
    if q <= p:
        return 0.0
    f_star = alpha * (q - p) / (1.0 - p)
    return max(0.0, min(capital, f_star * capital))


def convex_option_payoff(
    promoted: bool,
    loss_candidate: float,
    loss_muon_baseline: float,
    rung_loss_std: float,
    gamma: float = 1.0,
) -> float:
    """
    Convex call option payoff per share:
      Payoff = I[promoted] * (1 + gamma * max(0, L_muon - L_i) / sigma)
    """
    if not promoted:
        return 0.0
    sigma = max(float(rung_loss_std), 1e-4)
    excess = max(0.0, float(loss_muon_baseline) - float(loss_candidate))
    return 1.0 + float(gamma) * (excess / sigma)


@dataclass
class CriticAccount:
    critic_id: str
    role: str
    capital: float = 100.0
    holdings: Dict[str, float] = field(default_factory=dict)
    predictions: List[Dict] = field(default_factory=list)


class PersistentCriticLedger:
    """Tracks critic capital across episodes with a minimum survival floor."""

    def __init__(self, roles: List[str], initial_capital: float = 100.0, min_floor: float = 20.0):
        self.min_floor = float(min_floor)
        self.accounts: Dict[str, CriticAccount] = {
            f"critic_{idx:02d}": CriticAccount(
                critic_id=f"critic_{idx:02d}",
                role=role,
                capital=float(initial_capital),
            )
            for idx, role in enumerate(roles)
        }

    def total_capital(self) -> float:
        return sum(acc.capital for acc in self.accounts.values())

    def reset_episode_holdings(self, carry_capital: bool = True, initial_capital: float = 100.0):
        for acc in self.accounts.values():
            acc.holdings.clear()
            if carry_capital:
                acc.capital = max(self.min_floor, acc.capital)
            else:
                acc.capital = float(initial_capital)

    def settle_rung_options(self, unit_payoffs: Dict[str, float]) -> Dict[str, float]:
        """Settle all critic holdings using per-item unit payoffs; return realized PnL per critic."""
        payouts: Dict[str, float] = {}
        for cid, acc in self.accounts.items():
            gain = 0.0
            for item_id, shares in acc.holdings.items():
                gain += shares * unit_payoffs.get(item_id, 0.0)
            acc.capital += gain
            acc.holdings.clear()
            payouts[cid] = round(gain, 4)
        return payouts
