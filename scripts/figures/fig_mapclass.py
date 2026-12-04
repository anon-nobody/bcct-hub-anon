"""Figure: the verdict on a pair depends on the map class.

For all 190 vision-atlas pairs, CKA against (a) the scale-free orthogonal ratio used previously
(orthogonal Procrustes over the atlas MLP) and (b) the similarity-over-affine ratio tau_sim.
The 35 pairs with CKA > 0.55 and previous tau < 0.2 are highlighted in both panels.
Inputs: data/experiments/transport_map_classes.json, data/experiments/map_hierarchy_atlas.json.
Output: paper/figures/fig_mapclass.pdf
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    old = {r["key"]: r for r in json.loads((ROOT / "data/experiments/transport_map_classes.json").read_text())["pairs"]}
    new = {r["key"]: r for r in json.loads((ROOT / "data/experiments/map_hierarchy_atlas.json").read_text())["pairs"]}
    keys = sorted(old)
    cka = [old[k]["s_global"] for k in keys]
    t_old = [old[k]["pair_tau"] for k in keys]
    t_new = [new[k]["weighted_tau_sim_min"] for k in keys]
    flag = [c > 0.55 and t < 0.2 for c, t in zip(cka, t_old, strict=True)]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharex=True, sharey=True)
    for ax, t, title in ((axes[0], t_old, "(a)"), (axes[1], t_new, "(b)")):
        ax.scatter([c for c, f in zip(cka, flag, strict=True) if not f], [v for v, f in zip(t, flag, strict=True) if not f],
                   s=9, c="#8c8c8c", alpha=0.7, label="other pairs")
        ax.scatter([c for c, f in zip(cka, flag, strict=True) if f], [v for v, f in zip(t, flag, strict=True) if f],
                   s=12, c="#c0504d", label=r"CKA$>$0.55, previous $\tau<$0.2 (35)")
        ax.axvline(0.55, color="#555555", lw=0.6, ls=":")
        ax.axhline(0.2, color="#555555", lw=0.6, ls=":")
        ax.set_xlabel(r"CKA ($S_{\mathrm{global}}$)")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(r"$\tau$")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    out = ROOT / "paper/figures/fig_mapclass.pdf"
    fig.savefig(out, bbox_inches="tight")
    subprocess.run(["bash", str(ROOT / "scripts/figures/outline_fonts.sh"), str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
