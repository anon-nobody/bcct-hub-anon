"""Build data/atlas_v3.json: the vision atlas with the map-hierarchy transport quantities.

Copies data/atlas.json and, for every pair, replaces tau with the variance-weighted
tau_sim = R^2_sim / R^2_aff (worse direction; from map_hierarchy_atlas.json), keeps the previous
scale-free orthogonal tau as tau_orth_v2, adds R^2_sim and R^2_aff (worse direction), recomputes
TAI from the affine R^2 of the two directions, and re-applies the regime rule with the new tau.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def regime(r_mean: float, s_local: float, tau: float) -> str:
    if r_mean < 2.0:
        return "Collapsed"
    if s_local < 0.05:
        return "Divergent"
    return "Local-Only" if tau < 0.5 else "Convergent"


def main() -> None:
    atlas = json.loads((ROOT / "data/atlas.json").read_text())
    mh = {r["key"]: r for r in json.loads((ROOT / "data/experiments/map_hierarchy_atlas.json").read_text())["pairs"]}
    br = {m: v["metrics"]["bitrate"] for m, v in atlas["models"].items()}
    for key, v in atlas["pairwise"].items():
        r = mh[key]
        ab, ba = r["a_to_b"]["weighted"], r["b_to_a"]["weighted"]
        v["tau_orth_v2"], v["tau_orth_v2_a_to_b"], v["tau_orth_v2_b_to_a"] = v["tau"], v["tau_a_to_b"], v["tau_b_to_a"]
        v["tau_a_to_b"], v["tau_b_to_a"] = round(ab["tau_sim"], 4), round(ba["tau_sim"], 4)
        v["tau"] = min(v["tau_a_to_b"], v["tau_b_to_a"])
        v["r2_sim"], v["r2_aff"] = round(min(ab["sim"], ba["sim"]), 4), round(min(ab["aff"], ba["aff"]), 4)
        hi = max(ab["aff"], ba["aff"])
        v["tai"] = round(abs(ab["aff"] - ba["aff"]) / hi, 4) if hi > 1e-10 else 0.0
        a, b = (x.strip() for x in key.split("<->"))
        v["regime_v2"] = v["regime"]
        v["regime"] = regime((br[a] + br[b]) / 2, v["s_local"], v["tau"])
    atlas.setdefault("metadata", {})["transport_definition"] = (
        "v3: tau = R2_sim / R2_aff (variance-weighted held-out R2; similarity Procrustes over ridge), "
        "worse direction; previous scale-free orthogonal/MLP tau kept as tau_orth_v2")
    out = ROOT / "data/atlas_v3.json"
    out.write_text(json.dumps(atlas, indent=1))
    from collections import Counter
    print(Counter(v["regime"] for v in atlas["pairwise"].values()), f"saved -> {out}")


if __name__ == "__main__":
    main()
