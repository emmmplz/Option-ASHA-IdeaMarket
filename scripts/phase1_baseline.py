import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from scipy.stats import kendalltau, spearmanr

from ideamarket_v2.benchmarks.optimizers import Lion, Muon, SignSGD
from ideamarket_v2.benchmarks.synthetic_task import (
    SyntheticMultiClassDataset,
    get_device,
    train_and_eval,
)
from ideamarket_v2.sandbox.runner import run_candidate_in_sandbox


SAMPLE_SANDBOX_CODE = """
import torch
def build_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
"""


def main():
    device = get_device("auto")
    print(f"=== Phase 1: Environment & Benchmark A Baseline ({device}) ===")
    if device.type == "xpu":
        print("XPU Device:", torch.xpu.get_device_name(0))

    dataset = SyntheticMultiClassDataset(data_seed=2026)
    seeds = [42, 123, 456]
    rungs = (50, 200, 800, 3200)

    # 1. 3-seed AdamW & Muon baselines
    baselines = {
        "AdamW_3e-3": lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01),
        "Muon_2e-2": lambda m: Muon(m.parameters(), lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.01),
    }
    baseline_results = {}
    for name, factory in baselines.items():
        runs = []
        for s in seeds:
            res = train_and_eval(
                optimizer_factory=factory,
                dataset=dataset,
                steps=3200,
                seed=s,
                eval_held_out=True,
                checkpoints=rungs,
            )
            runs.append(res)
            print(
                f"[{name} | seed={s}] val_loss={res['val_loss']:.5f}, "
                f"test_loss={res['test_loss']:.5f}, test_acc={res['test_acc']:.4f}, "
                f"time={res['elapsed_sec']:.2f}s"
            )
        baseline_results[name] = {
            "runs": runs,
            "val_loss_mean": round(statistics.mean(r["val_loss"] for r in runs), 6),
            "val_loss_std": round(statistics.stdev(r["val_loss"] for r in runs), 6),
            "test_loss_mean": round(statistics.mean(r["test_loss"] for r in runs), 6),
            "test_loss_std": round(statistics.stdev(r["test_loss"] for r in runs), 6),
            "elapsed_sec_mean": round(statistics.mean(r["elapsed_sec"] for r in runs), 3),
        }

    # 2. Proxy correlation check (r1=200, r2=800 vs r3=3200) across 10 diverse optimizers
    print("\n=== Proxy Rank Correlation Check (r1=200, r2=800 vs r3=3200) ===")
    proxy_suite = {
        "AdamW_3e-3": lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01),
        "AdamW_1e-3": lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01),
        "AdamW_5e-4": lambda m: torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.01),
        "Muon_2e-2": lambda m: Muon(m.parameters(), lr=0.02, momentum=0.95, ns_steps=5),
        "Muon_1e-2": lambda m: Muon(m.parameters(), lr=0.01, momentum=0.95, ns_steps=5),
        "Muon_4e-2": lambda m: Muon(m.parameters(), lr=0.04, momentum=0.95, ns_steps=5),
        "Muon_ns3": lambda m: Muon(m.parameters(), lr=0.02, momentum=0.90, ns_steps=3),
        "Lion_1e-3": lambda m: Lion(m.parameters(), lr=1e-3, weight_decay=0.01),
        "Lion_3e-4": lambda m: Lion(m.parameters(), lr=3e-4, weight_decay=0.01),
        "SignSGD_1e-3": lambda m: SignSGD(m.parameters(), lr=1e-3, momentum=0.9),
    }

    proxy_records = []
    for name, factory in proxy_suite.items():
        res = train_and_eval(
            optimizer_factory=factory,
            dataset=dataset,
            steps=3200,
            seed=42,
            eval_held_out=False,
            checkpoints=(200, 800, 3200),
        )
        r1 = res["rung_history"][200]["val_loss"]
        r2 = res["rung_history"][800]["val_loss"]
        r3 = res["rung_history"][3200]["val_loss"]
        proxy_records.append({"name": name, "r1": r1, "r2": r2, "r3": r3, "time": res["elapsed_sec"]})
        print(f"  {name:14s} | r1={r1:.5f} | r2={r2:.5f} | r3={r3:.5f} | {res['elapsed_sec']:.2f}s")

    r1_vals = [x["r1"] for x in proxy_records]
    r2_vals = [x["r2"] for x in proxy_records]
    r3_vals = [x["r3"] for x in proxy_records]
    tau_r1, p_r1 = kendalltau(r1_vals, r3_vals)
    tau_r2, p_r2 = kendalltau(r2_vals, r3_vals)
    rho_r1, _ = spearmanr(r1_vals, r3_vals)
    rho_r2, _ = spearmanr(r2_vals, r3_vals)
    print(f"Kendall tau (r1 vs r3): {tau_r1:.4f} (p={p_r1:.4f}), Spearman rho: {rho_r1:.4f}")
    print(f"Kendall tau (r2 vs r3): {tau_r2:.4f} (p={p_r2:.4f}), Spearman rho: {rho_r2:.4f}")

    # 3. Subprocess sandbox smoke test
    print("\n=== Subprocess Sandbox Smoke Test (r0=50) ===")
    sbx_res = run_candidate_in_sandbox(SAMPLE_SANDBOX_CODE, steps=50, seed=42, repo_root=str(ROOT))
    print("Sandbox ok:", sbx_res["ok"], "val_loss:", sbx_res["val_loss"], "elapsed:", sbx_res["elapsed_sec"])

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "device": str(device),
        "xpu_name": torch.xpu.get_device_name(0) if device.type == "xpu" else None,
        "baselines": baseline_results,
        "proxy_correlation": {
            "records": proxy_records,
            "tau_r1_r3": round(float(tau_r1), 4),
            "p_r1_r3": round(float(p_r1), 4),
            "rho_r1_r3": round(float(rho_r1), 4),
            "tau_r2_r3": round(float(tau_r2), 4),
            "p_r2_r3": round(float(p_r2), 4),
            "rho_r2_r3": round(float(rho_r2), 4),
        },
        "sandbox_smoke": sbx_res,
    }
    report_path = out_dir / "phase1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1 report to {report_path}")


if __name__ == "__main__":
    main()
