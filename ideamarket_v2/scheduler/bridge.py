import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class VersionNode:
    version_id: str
    code: str
    summary: str
    rung_losses: Dict[int, float] = field(default_factory=dict)
    passed_r0: bool = False


class VersionTree:
    """
    Maintains a player's proposal history with monotonic rollback protection:
    a new version replaces the active submission only if it passes r0 smoke testing
    and does not degrade beyond `tolerance` relative to the player's best version at that rung.
    """

    def __init__(self, player_id: str, tolerance: float = 0.005):
        self.player_id = player_id
        self.tolerance = float(tolerance)
        self.versions: Dict[str, VersionNode] = {}
        self.active_version_id: Optional[str] = None
        self.best_version_id: Optional[str] = None
        self.best_loss_by_rung: Dict[int, float] = {}
        self.rollbacks: int = 0
        self.revisions: int = 0
        self.improvements: int = 0

    def register_submission(
        self,
        version_id: str,
        code: str,
        summary: str,
        rung_idx: int,
        val_loss: float,
        passed_r0: bool,
    ) -> Tuple[bool, str]:
        node = VersionNode(
            version_id=version_id,
            code=code,
            summary=summary,
            rung_losses={rung_idx: val_loss},
            passed_r0=passed_r0,
        )
        self.versions[version_id] = node

        if self.active_version_id is None:
            self.active_version_id = version_id
            if passed_r0:
                self.best_version_id = version_id
                self.best_loss_by_rung[rung_idx] = val_loss
            return True, "initial_accepted"

        self.revisions += 1
        prev_best = self.best_loss_by_rung.get(rung_idx)
        if not passed_r0:
            self.rollbacks += 1
            return False, "rollback_failed_r0"

        if prev_best is not None and val_loss > prev_best + self.tolerance:
            self.rollbacks += 1
            return False, f"rollback_degraded ({val_loss:.5f} > {prev_best:.5f} + {self.tolerance})"

        if prev_best is None or val_loss < prev_best:
            if prev_best is not None:
                self.improvements += 1
            self.best_loss_by_rung[rung_idx] = val_loss
            self.best_version_id = version_id
        self.active_version_id = version_id
        return True, "accepted"


def compute_composite_scores(
    val_losses: Dict[str, float],
    market_values: Dict[str, float],
    lambda_k: float,
) -> Dict[str, float]:
    """
    Compute S_{i,k} = (1 - lambda_k) * L_tilde_{i,k} + lambda_k * V_hat_{i,k},
    where both empirical quality (-val_loss) and market value are z-normalized (or min-max normalized).
    """
    ids = list(val_losses.keys())
    if not ids:
        return {}

    def _norm(vals: Dict[str, float], higher_is_better: bool = True) -> Dict[str, float]:
        xs = [vals[i] if higher_is_better else -vals[i] for i in ids]
        lo, hi = min(xs), max(xs)
        if hi - lo < 1e-12:
            return {i: 0.5 for i in ids}
        return {i: ((vals[i] if higher_is_better else -vals[i]) - lo) / (hi - lo) for i in ids}

    emp_norm = _norm(val_losses, higher_is_better=False)
    mkt_norm = _norm({i: market_values.get(i, 0.0) for i in ids}, higher_is_better=True)
    return {
        i: (1.0 - lambda_k) * emp_norm[i] + lambda_k * mkt_norm[i]
        for i in ids
    }


def select_asha_promotions(
    composite_scores: Dict[str, float],
    eta: int = 2,
    min_promote: int = 1,
) -> List[str]:
    """Promote top 1/eta candidates by composite score."""
    if not composite_scores:
        return []
    k = max(min_promote, len(composite_scores) // eta)
    ranked = sorted(composite_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [pid for pid, _ in ranked[:k]]


class SubagentFileBridge:
    """
    Decoupled JSON file bridge so external subagents (or an API client later)
    can fulfill Player/Critic prompts without touching the core deterministic engine.
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def write_pending_tasks(self, stage_name: str, tasks: List[Dict]) -> Path:
        path = self.run_dir / f"pending_{stage_name}.json"
        path.write_text(json.dumps({"stage": stage_name, "tasks": tasks}, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def read_responses(self, stage_name: str) -> Dict:
        path = self.run_dir / f"responses_{stage_name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Expected response file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
