import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = (ROOT / "scripts").resolve()
JOBS_DIR = ROOT / "jobs"
QUEUE_DIR = JOBS_DIR / "queue"
RUNNING_DIR = JOBS_DIR / "running"
DONE_DIR = JOBS_DIR / "done"
LOGS_DIR = JOBS_DIR / "logs"
STATUS_FILE = JOBS_DIR / "watcher_status.json"


def write_status(state: str, current_job: str = None):
    payload = {
        "state": state,
        "current_job": current_job,
        "python": sys.executable,
        "pid": os.getpid(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    STATUS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_job(job_file: Path):
    job_id = job_file.stem
    running_file = RUNNING_DIR / job_file.name
    job_file.replace(running_file)
    spec = json.loads(running_file.read_text(encoding="utf-8"))

    rel_script = spec["script"]
    args = [str(a) for a in spec.get("args", [])]
    script_path = (ROOT / rel_script).resolve()

    # Safety guard: only execute .py scripts inside <repo_root>/scripts
    if SCRIPTS_DIR not in script_path.parents or script_path.suffix != ".py" or not script_path.exists():
        result = {
            "job_id": job_id,
            "ok": False,
            "error": f"Rejected script path outside scripts/: {rel_script}",
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        (DONE_DIR / job_file.name).write_text(json.dumps(result, indent=2), encoding="utf-8")
        running_file.unlink(missing_ok=True)
        return

    log_path = LOGS_DIR / f"{job_id}.log"
    write_status("running", job_id)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting {job_id}: {rel_script} {' '.join(args)}", flush=True)

    t0 = time.perf_counter()
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [sys.executable, str(script_path), *args],
            cwd=str(ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    elapsed = round(time.perf_counter() - t0, 2)
    result = {
        "job_id": job_id,
        "script": rel_script,
        "args": args,
        "exit_code": proc.returncode,
        "ok": proc.returncode == 0,
        "elapsed_sec": elapsed,
        "log_file": str(log_path.relative_to(ROOT)),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (DONE_DIR / job_file.name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    running_file.unlink(missing_ok=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Finished {job_id} (rc={proc.returncode}, {elapsed}s)", flush=True)
    write_status("idle", None)


def main():
    for d in (QUEUE_DIR, RUNNING_DIR, DONE_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"IdeaMarket Local Watcher started ({sys.executable})", flush=True)
    print(f"Watching {QUEUE_DIR} ... (keep this window minimized; Ctrl+C to stop)", flush=True)
    write_status("idle", None)

    try:
        while True:
            queued = sorted(QUEUE_DIR.glob("*.json"))
            if queued:
                run_job(queued[0])
            else:
                time.sleep(2.0)
    except KeyboardInterrupt:
        write_status("stopped", None)
        print("\nWatcher stopped.", flush=True)


if __name__ == "__main__":
    main()
