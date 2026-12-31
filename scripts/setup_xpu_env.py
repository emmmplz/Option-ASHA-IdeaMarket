import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, check=True):
    print(">>>", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, check=check)
    return proc.returncode


def main():
    conda_root = Path(sys.executable).parent
    conda_exe = conda_root / "Scripts" / "conda.exe"
    if not conda_exe.exists():
        conda_exe = conda_root / "condabin" / "conda.bat"
    if not conda_exe.exists():
        found = shutil.which("conda")
        if not found:
            raise RuntimeError("Could not find conda executable.")
        conda_exe = Path(found)

    env_dir = conda_root / "envs" / "ideamarket-xpu"
    env_py = env_dir / "python.exe"

    if not env_py.exists():
        print("=== Step 1: Creating conda env ideamarket-xpu (python=3.11) ===", flush=True)
        run([str(conda_exe), "create", "-n", "ideamarket-xpu", "python=3.11", "-y"])
    else:
        print("=== Step 1: Env ideamarket-xpu already exists ===", flush=True)

    print("=== Step 2: Installing PyTorch XPU wheels ===", flush=True)
    run([
        str(env_py), "-m", "pip", "install", "--upgrade", "pip",
    ])
    run([
        str(env_py), "-m", "pip", "install",
        "torch", "torchvision",
        "--index-url", "https://download.pytorch.org/whl/xpu",
    ])

    print("=== Step 3: Installing scientific dependencies ===", flush=True)
    run([
        str(env_py), "-m", "pip", "install",
        "numpy", "scipy", "pandas", "matplotlib", "pyyaml",
    ])

    print("=== Step 4: Verifying Intel Arc XPU ===", flush=True)
    verify_code = (
        "import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'; "
        "import torch; "
        "print('TORCH:', torch.__version__); "
        "ok = hasattr(torch, 'xpu') and torch.xpu.is_available(); "
        "print('XPU_AVAILABLE:', ok); "
        "if ok:\n"
        "    print('XPU_DEVICE:', torch.xpu.get_device_name(0)); "
        "    x = torch.randn(256, 256, device='xpu', dtype=torch.bfloat16); "
        "    y = x @ x.T; torch.xpu.synchronize(); "
        "    print('XPU_BF16_OK:', bool(torch.isfinite(y).all().item()))"
    )
    run([str(env_py), "-c", verify_code])


if __name__ == "__main__":
    main()
