import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional


WORKER_SCRIPT = r'''
import importlib.util
import json
import os
import sys
import traceback

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

repo_root = sys.argv[1]
opt_file = sys.argv[2]
params_json = sys.argv[3]
sys.path.insert(0, repo_root)

params = json.loads(params_json)

try:
    spec = importlib.util.spec_from_file_location("candidate_opt", opt_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_optimizer"):
        raise RuntimeError("Candidate module must define build_optimizer(model).")

    from ideamarket_v2.benchmarks.synthetic_task import SyntheticMultiClassDataset, train_and_eval

    dataset = SyntheticMultiClassDataset(data_seed=params.get("data_seed", 2026))
    res = train_and_eval(
        optimizer_factory=mod.build_optimizer,
        dataset=dataset,
        steps=params["steps"],
        seed=params.get("seed", 42),
        batch_size=params.get("batch_size", 256),
        device_pref=params.get("device", "auto"),
        max_wall_seconds=params.get("max_wall_seconds"),
        eval_held_out=params.get("eval_held_out", False),
    )
    res["ok"] = not res["diverged"]
    res["error"] = "Training diverged (NaN/Inf)" if res["diverged"] else None
except Exception as e:
    res = {
        "ok": False,
        "diverged": True,
        "val_loss": 99.0,
        "val_acc": 0.0,
        "test_loss": 99.0 if params.get("eval_held_out", False) else None,
        "test_acc": 0.0 if params.get("eval_held_out", False) else None,
        "steps_completed": 0,
        "elapsed_sec": 0.0,
        "error": f"{type(e).__name__}: {e}",
        "traceback": traceback.format_exc(limit=8),
    }

print("__SANDBOX_RESULT__" + json.dumps(res))
'''


def run_candidate_in_sandbox(
    code_str: str,
    steps: int,
    seed: int = 42,
    max_wall_seconds: Optional[float] = None,
    hard_timeout_sec: int = 180,
    eval_held_out: bool = False,
    device: str = "auto",
    repo_root: Optional[str] = None,
) -> Dict:
    """
    Execute candidate optimizer Python code in a fresh isolated subprocess so GPU memory
    is completely reclaimed after exit and crashes/OOMs cannot poison the main engine.
    """
    root = str(Path(repo_root or Path(__file__).resolve().parents[2]))
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    with tempfile.TemporaryDirectory(prefix="ideamarket_sbx_") as tmpdir:
        opt_path = Path(tmpdir) / "candidate_opt.py"
        worker_path = Path(tmpdir) / "worker.py"
        opt_path.write_text(code_str, encoding="utf-8")
        worker_path.write_text(WORKER_SCRIPT, encoding="utf-8")

        params = {
            "steps": steps,
            "seed": seed,
            "max_wall_seconds": max_wall_seconds,
            "eval_held_out": eval_held_out,
            "device": device,
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(worker_path), root, str(opt_path), json.dumps(params)],
                capture_output=True,
                text=True,
                timeout=hard_timeout_sec,
                env=env,
            )
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith("__SANDBOX_RESULT__"):
                    return json.loads(line[len("__SANDBOX_RESULT__") :])
            return {
                "ok": False,
                "diverged": True,
                "val_loss": 99.0,
                "val_acc": 0.0,
                "steps_completed": 0,
                "elapsed_sec": 0.0,
                "error": f"No sandbox marker in stdout (rc={proc.returncode}): {proc.stderr[-500:]}",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "diverged": True,
                "timed_out": True,
                "val_loss": 99.0,
                "val_acc": 0.0,
                "steps_completed": 0,
                "elapsed_sec": float(hard_timeout_sec),
                "error": f"Hard subprocess timeout ({hard_timeout_sec}s)",
            }
