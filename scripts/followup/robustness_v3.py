"""Robustness checks re-run with the v3 transport quantity (tau_sim = R^2_sim / R^2_aff, weighted).

1. STL-10 probe set: tau_sim on the 28 STL-10 pairs (8 models, data/features_stl10), S_local and
   bitrates from data/stl10_atlas.json; regime agreement with the CIFAR-100 v3 labels.
2. Probe count: 2,000 instead of 5,000 CIFAR-100 probes (fixed random subset) for all 190 pairs,
   S_local recomputed (100 permutations) and tau_sim recomputed; regime agreement with v3.
3. Neighborhood size: stored S_local at k in {3,...,100} for the 15 test pairs
   (data/experiments/knn_sensitivity.json) with the v3 tau; label stability across k.
4. Bitrate proxies: regime labels with each proxy's per-model bitrate (data/bitrate_estimator_robustness.json)
   and the v3 tau; agreement with the effective-rank labels.
5. Thresholds: regime shares for S_local cut in {0.03, 0.05, 0.07} x tau cut in {0.4, 0.5, 0.6}.
6. Scorer: Spearman and label agreement between variance-weighted and uniform per-dimension tau_sim;
   distribution of the selected ridge penalty.
Output: data/experiments/robustness_v3.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from map_hierarchy import DEV, directional  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compute_alignment_atlas import load_features  # noqa: E402

from latent.metrics.alignment import null_calibrated_mutual_knn  # noqa: E402


def regime(r_mean: float, s_local: float, tau: float, s_cut: float = 0.05, t_cut: float = 0.5) -> str:
    if r_mean < 2.0:
        return "Collapsed"
    if s_local < s_cut:
        return "Divergent"
    return "Local-Only" if tau < t_cut else "Convergent"


def tau_sim(fa: torch.Tensor, fb: torch.Tensor) -> float:
    return min(directional(fa, fb)["weighted"]["tau_sim"], directional(fb, fa)["weighted"]["tau_sim"])


def main() -> None:
    v3 = json.loads((ROOT / "data/atlas_v3.json").read_text())
    pw, models = v3["pairwise"], v3["models"]
    br = {m: v["metrics"]["bitrate"] for m, v in models.items()}
    res: dict = {}

    # 1. STL-10
    stl = json.loads((ROOT / "data/stl10_atlas.json").read_text())
    sbr = {m: v["bitrate"] for m, v in stl["models"].items()}
    sf = {m: torch.load(ROOT / f"data/features_stl10/{m}.pt", weights_only=False)["features"].float().to(DEV)
          for m in sbr}
    rows = []
    for p in stl["pairs"]:
        a, b = p["model_a"], p["model_b"]
        t = tau_sim(sf[a], sf[b])
        lab = regime((sbr[a] + sbr[b]) / 2, p["s_local"], t)
        key = f"{a} <-> {b}" if f"{a} <-> {b}" in pw else f"{b} <-> {a}"
        rows.append({"pair": key, "tau_sim_stl10": round(t, 4), "tau_sim_cifar": pw[key]["tau"],
                     "regime_stl10": lab, "regime_cifar": pw[key]["regime"]})
    res["stl10"] = {"n": len(rows), "agree": sum(r["regime_stl10"] == r["regime_cifar"] for r in rows),
                    "spearman_tau": round(float(spearmanr([r["tau_sim_stl10"] for r in rows],
                                                          [r["tau_sim_cifar"] for r in rows])[0]), 3),
                    "pairs": rows}
    print("STL-10", res["stl10"]["agree"], "/", res["stl10"]["n"], "rho", res["stl10"]["spearman_tau"], flush=True)

    # 2. Probe count 2,000
    feats = load_features(ROOT / "data/features")
    gen = torch.Generator().manual_seed(0)
    sub = torch.randperm(5000, generator=gen)[:2000]
    rows = []
    for key, v in pw.items():
        a, b = (x.strip() for x in key.split("<->"))
        fa = feats[a]["features"][sub].float().to(DEV)
        fb = feats[b]["features"][sub].float().to(DEV)
        s_loc, _, _ = null_calibrated_mutual_knn(fa, fb, k=10, n_permutations=100, seed=42)
        t = tau_sim(fa, fb)
        rows.append({"pair": key, "s_local": round(float(s_loc), 4), "tau_sim": round(t, 4),
                     "regime": regime((br[a] + br[b]) / 2, float(s_loc), t), "regime_full": v["regime"]})
    res["n2000"] = {"n": len(rows), "agree": sum(r["regime"] == r["regime_full"] for r in rows),
                    "spearman_tau": round(float(spearmanr([r["tau_sim"] for r in rows],
                                                          [pw[r["pair"]]["tau"] for r in rows])[0]), 3),
                    "pairs": rows}
    print("N=2000", res["n2000"]["agree"], "/", res["n2000"]["n"], flush=True)

    # 3. k sweep
    ks = json.loads((ROOT / "data/experiments/knn_sensitivity.json").read_text())
    rows, stable = [], 0
    for p in ks["results"]:
        a, b = (x.strip() for x in p["pair"].split("<->"))
        key = f"{a} <-> {b}" if f"{a} <-> {b}" in pw else f"{b} <-> {a}"
        labs = {k: regime((br[a] + br[b]) / 2, r["s_local"], pw[key]["tau"]) for k, r in p["regimes"].items()}
        stable += len(set(labs.values())) == 1
        rows.append({"pair": key, "tau_sim": pw[key]["tau"], "labels": labs})
    res["k_sweep"] = {"n": len(rows), "stable": stable, "k_values": ks["k_values"], "pairs": rows}

    # 4. Bitrate proxies
    be = json.loads((ROOT / "data/bitrate_estimator_robustness.json").read_text())
    labs: dict = {}
    for est in be["estimators"]:
        mb = {m: v[est] for m, v in be["model_bitrates"].items()}
        labs[est] = {key: regime((mb[a.strip()] + mb[b.strip()]) / 2, v["s_local"], v["tau"])
                     for key, v in pw.items() for a, b in [key.split("<->")]}
    res["bitrate_proxies"] = {est: {"agree_with_effective_rank": sum(labs[est][k] == labs["effective_rank"][k] for k in pw),
                                    "counts": dict(Counter(labs[est].values()))} for est in be["estimators"]}

    # 5. Thresholds
    grid = {}
    for s_cut in (0.03, 0.05, 0.07):
        for t_cut in (0.4, 0.5, 0.6):
            c = Counter(regime(br[a.strip()] / 2 + br[b.strip()] / 2, v["s_local"], v["tau"], s_cut, t_cut)
                        for key, v in pw.items() for a, b in [key.split("<->")])
            grid[f"s={s_cut},tau={t_cut}"] = {k: round(n / len(pw), 3) for k, n in sorted(c.items())}
    res["thresholds"] = grid

    # 6. Scorer and ridge penalty
    mh = json.loads((ROOT / "data/experiments/map_hierarchy_atlas.json").read_text())["pairs"]
    w = np.array([r["weighted_tau_sim_min"] for r in mh])
    u = np.array([r["uniform_tau_sim_min"] for r in mh])
    res["scorer"] = {"spearman_weighted_uniform": round(float(spearmanr(w, u)[0]), 3),
                     "same_side_of_0.5": int(((w >= 0.5) == (u >= 0.5)).sum()), "n": len(mh),
                     "ridge_alpha_counts": dict(Counter(str(r[d]["ridge_alpha"]) for r in mh for d in ("a_to_b", "b_to_a")))}
    out = ROOT / "data/experiments/robustness_v3.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("pairs",)} if isinstance(v, dict) else v
                      for k, v in res.items()}, indent=1)[:3000])
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
