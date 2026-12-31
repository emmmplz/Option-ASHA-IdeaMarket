import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import torch

print("PYTHON:", sys.executable, sys.version.split()[0])
print("TORCH:", torch.__version__)
ok = hasattr(torch, "xpu") and torch.xpu.is_available()
print("XPU_AVAILABLE:", ok)
if ok:
    print("XPU_DEVICE:", torch.xpu.get_device_name(0))
    x = torch.randn(256, 256, device="xpu", dtype=torch.bfloat16)
    y = x @ x.T
    torch.xpu.synchronize()
    print("XPU_BF16_OK:", bool(torch.isfinite(y).all().item()))
