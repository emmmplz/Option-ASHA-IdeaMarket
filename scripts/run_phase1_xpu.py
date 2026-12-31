import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    env_py = Path(sys.executable).parent / "envs" / "ideamarket-xpu" / "python.exe"
    if not env_py.exists():
        raise FileNotFoundError(
            f"ideamarket-xpu environment not found at {env_py}. "
            "Please run `python scripts/setup_xpu_env.py` first."
        )

    print("=== Step 1: Verifying Intel Arc XPU ===", flush=True)
    subprocess.run([str(env_py), str(root / "scripts" / "verify_xpu.py")], cwd=str(root), check=False)
    print("\n=== Step 2: Running Phase 1 Baselines & Proxy Correlation ===", flush=True)
    proc = subprocess.run([str(env_py), str(root / "scripts" / "phase1_baseline.py")], cwd=str(root))
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
