import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import subprocess
import sys
from pathlib import Path
import torch

print("PYTHON:", sys.executable, sys.version.split()[0])
print("TORCH:", torch.__version__)
has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
print("XPU_AVAILABLE:", has_xpu)

envs_dir = Path(sys.executable).parent / "envs"
if envs_dir.exists():
    print("CONDA_ENVS_DIR:", envs_dir)
    for d in sorted(envs_dir.iterdir()):
        py = d / "python.exe"
        if py.exists():
            try:
                out = subprocess.check_output(
                    [str(py), "-c", "import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'; import torch; print(torch.__version__, hasattr(torch, 'xpu') and torch.xpu.is_available())"],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=15,
                ).strip()
            except Exception as e:
                out = f"ERR/NO_TORCH: {e}"
            print(f"  ENV {d.name}: {out}")
else:
    print("NO_CONDA_ENVS_DIR_AT", envs_dir)
