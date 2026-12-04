"""Sensitivity of the vision-atlas regime distribution to the S_local and tau cut-offs.

Re-applies the regime rule (Collapsed if the pair's mean bitrate < 2; else Divergent if
S_local < s_cut; else Local-Only if tau < t_cut; else Convergent) to data/atlas.json with
s_cut in {0.03, 0.05, 0.07} and t_cut in {0.4, 0.5, 0.6}, and reports the share of each regime.
Output: data/experiments/regime_threshold_sensitivity.json
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/experiments/regime_threshold_sensitivity.json"


def main() -> None:
    atlas = json.loads((ROOT / "data/atlas.json").read_text())
    br = {m: v["metrics"]["bitrate"] for m, v in atlas["models"].items()}
    pairs = atlas["pairwise"]
    grid = {}
    for s_cut in (0.03, 0.05, 0.07):
        for t_cut in (0.4, 0.5, 0.6):
            counts: Counter[str] = Counter()
            for key, v in pairs.items():
                a, b = (x.strip() for x in key.split("<->"))
                if (br[a] + br[b]) / 2 < 2.0:
                    counts["Collapsed"] += 1
                elif v["s_local"] < s_cut:
                    counts["Divergent"] += 1
                elif v["tau"] < t_cut:
                    counts["Local-Only"] += 1
                else:
                    counts["Convergent"] += 1
            n = sum(counts.values())
            grid[f"s={s_cut},tau={t_cut}"] = {k: round(c / n, 3) for k, c in sorted(counts.items())}
    lo = [g.get("Local-Only", 0.0) for g in grid.values()]
    cv = [g.get("Convergent", 0.0) for g in grid.values()]
    res = {"n_pairs": len(pairs), "grid": grid, "local_only_range": [min(lo), max(lo)],
           "convergent_range": [min(cv), max(cv)]}
    for k, g in grid.items():
        print(k, g)
    print("Local-Only share range", res["local_only_range"], "Convergent share range", res["convergent_range"])
    OUT.write_text(json.dumps(res, indent=1))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
