"""Language-model atlas with the map-hierarchy transport quantities (v3).

Uses the cached features in data/llm_features/ at each model's representative layer (as stored in
data/llm_atlas.json), computes map_hierarchy.directional() in both directions for all 36 pairs,
and writes data/llm_atlas_v3.json: llm_atlas.json with tau replaced by the variance-weighted
tau_sim (worse direction), R^2_sim / R^2_aff added, the previous tau kept as tau_orth_v2, and the
regime rule re-applied.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from map_hierarchy import DEV, directional  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    atlas = json.loads((ROOT / "data/llm_atlas.json").read_text())
    feats = {}
    for name, m in atlas["models"].items():
        lf = torch.load(ROOT / f"data/llm_features/{name}.pt", weights_only=True)["layer_features"]
        feats[name] = lf[m["rep_layer"]].float().to(DEV)
    for key, v in atlas["pairwise"].items():
        a, b = (x.strip() for x in key.split("<->"))
        ab, ba = directional(feats[a], feats[b])["weighted"], directional(feats[b], feats[a])["weighted"]
        v["tau_orth_v2"] = v["tau"]
        v["tau_a_to_b"], v["tau_b_to_a"] = round(ab["tau_sim"], 4), round(ba["tau_sim"], 4)
        v["tau"] = min(v["tau_a_to_b"], v["tau_b_to_a"])
        v["r2_sim"], v["r2_aff"] = round(min(ab["sim"], ba["sim"]), 4), round(min(ab["aff"], ba["aff"]), 4)
        r_mean = (atlas["models"][a]["bitrate"] + atlas["models"][b]["bitrate"]) / 2
        v["regime_v2"] = v["regime"]
        v["regime"] = ("Collapsed" if r_mean < 2 else "Divergent" if v["s_local"] < 0.05
                       else "Local-Only" if v["tau"] < 0.5 else "Convergent")
    out = ROOT / "data/llm_atlas_v3.json"
    out.write_text(json.dumps(atlas, indent=1))
    print(Counter(v["regime"] for v in atlas["pairwise"].values()), f"saved -> {out}")


if __name__ == "__main__":
    main()
