import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ideamarket_v2.sandbox.runner import run_candidate_in_sandbox


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/eval_batch.py <batch_request.json>")
    req_path = Path(sys.argv[1])
    if not req_path.is_absolute():
        req_path = ROOT / req_path

    req = json.loads(req_path.read_text(encoding="utf-8"))
    out_path = Path(req["output_path"])
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for item in req["candidates"]:
        cid = item["candidate_id"]
        steps = int(item["steps"])
        seeds = item.get("seeds", [42])
        eval_held_out = bool(item.get("eval_held_out", False))
        max_wall = item.get("max_wall_seconds")
        hard_timeout = int(item.get("hard_timeout_sec", 240))

        code_str = item.get("code")
        if not code_str and item.get("code_file"):
            cf = Path(item["code_file"])
            if not cf.is_absolute():
                cf = ROOT / cf
            code_str = cf.read_text(encoding="utf-8")

        seed_runs = []
        for s in seeds:
            print(f"[eval_batch] Running {cid} | steps={steps} | seed={s} | held_out={eval_held_out}", flush=True)
            res = run_candidate_in_sandbox(
                code_str=code_str,
                steps=steps,
                seed=int(s),
                max_wall_seconds=max_wall,
                hard_timeout_sec=hard_timeout,
                eval_held_out=eval_held_out,
                device=item.get("device", "auto"),
                repo_root=str(ROOT),
            )
            res["seed"] = int(s)
            seed_runs.append(res)
            print(
                f"  -> ok={res['ok']} val_loss={res['val_loss']:.5f} "
                f"test_loss={res.get('test_loss')} time={res['elapsed_sec']:.2f}s",
                flush=True,
            )

        ok_all = all(r["ok"] for r in seed_runs)
        val_losses = [r["val_loss"] for r in seed_runs]
        test_losses = [r["test_loss"] for r in seed_runs if r.get("test_loss") is not None]
        total_steps = sum(r.get("steps_completed", 0) for r in seed_runs)
        total_sec = sum(r.get("elapsed_sec", 0.0) for r in seed_runs)

        results.append(
            {
                "candidate_id": cid,
                "player_id": item.get("player_id"),
                "version_id": item.get("version_id"),
                "steps": steps,
                "ok": ok_all,
                "val_loss_mean": round(sum(val_losses) / len(val_losses), 6),
                "test_loss_mean": round(sum(test_losses) / len(test_losses), 6) if test_losses else None,
                "total_steps_consumed": total_steps,
                "total_elapsed_sec": round(total_sec, 3),
                "runs": seed_runs,
            }
        )

    payload = {
        "batch_id": req.get("batch_id", req_path.stem),
        "stage": req.get("stage", ""),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval_batch] Saved {len(results)} results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
