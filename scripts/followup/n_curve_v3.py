"""Dependence of tau (v3) on the number of probes N for all 190 vision-atlas pairs.

Nested random subsets of the 5,000 CIFAR-100 probes (one fixed permutation, seed 0) of size
N in {1000, 2000, 3000, 4000, 5000}; tau = worse direction of latent.metrics.transport_compatibility
(seed 42 split inside each subset). Reports per-N median tau, R^2_sim, R^2_aff, Spearman with N=5000,
and a per-pair fit tau(N) = tau_inf - b / N over the five points (median tau_inf).
Output: data/experiments/n_curve_v3.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compute_alignment_atlas import load_features  # noqa: E402

from latent.metrics.transport import transport_compatibility  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
NS = (1000, 2000, 3000, 4000, 5000)


def main() -> None:
    models = load_features(ROOT / "data/features")
    keys = sorted(json.loads((ROOT / "data/atlas_v3.json").read_text())["pairwise"])
    order = torch.randperm(5000, generator=torch.Generator().manual_seed(0))
    res: dict = {str(n): {} for n in NS}
    for key in keys:
        a, b = (t.strip() for t in key.split("<->"))
        fa = models[a]["features"].double().to(DEV)
        fb = models[b]["features"].double().to(DEV)
        for n in NS:
            idx = order[:n].to(DEV)
            ab = transport_compatibility(fa[idx], fb[idx])
            ba = transport_compatibility(fb[idx], fa[idx])
            res[str(n)][key] = {"tau": min(ab.tau, ba.tau), "r2_sim": min(ab.r2_sim, ba.r2_sim),
                                "r2_aff": min(ab.r2_aff, ba.r2_aff)}
        print(key, [round(res[str(n)][key]["tau"], 3) for n in NS], flush=True)
    summary: dict = {}
    full = [res["5000"][k]["tau"] for k in keys]
    for n in NS:
        t = [res[str(n)][k]["tau"] for k in keys]
        summary[str(n)] = {"median_tau": round(float(np.median(t)), 3),
                           "median_r2_sim": round(float(np.median([res[str(n)][k]["r2_sim"] for k in keys])), 3),
                           "median_r2_aff": round(float(np.median([res[str(n)][k]["r2_aff"] for k in keys])), 3),
                           "spearman_with_5000": round(float(spearmanr(t, full)[0]), 3),
                           "n_ge_0.5": int(sum(v >= 0.5 for v in t))}
    inv = np.array([1.0 / n for n in NS])
    tinf = []
    for k in keys:
        y = np.array([res[str(n)][k]["tau"] for n in NS])
        slope, icpt = np.polyfit(inv, y, 1)
        tinf.append(icpt)
    summary["median_tau_inf"] = round(float(np.median(tinf)), 3)
    summary["spearman_tau_inf_with_5000"] = round(float(spearmanr(tinf, full)[0]), 3)
    out = ROOT / "data/experiments/n_curve_v3.json"
    out.write_text(json.dumps({"summary": summary, "pairs": res}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
