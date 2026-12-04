"""Figure 2: controlled evidence with the v3 transport quantity tau = R^2_sim / R^2_aff.

(a) CIFAR-100 one-factor contrasts (supervised ViT reference, three seeds per encoder): tau between
    the reference and a variant that differs in one factor; mean over seed pairs with an
    encoder-level bootstrap 95% interval.
(b) tau against the share of training classes common to variant and reference: supervised ViT and
    supervised / SimCLR ResNet-18 on CIFAR-100 (means over seed pairs with min-max range) and the
    single-seed supervised ViT on Tiny-ImageNet.
Input: data/experiments/controlled_v3.json. Output: paper/figures/fig_validation.pdf
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
KEY = "weighted_tau_sim"


def main() -> None:
    d = json.loads((ROOT / "data/experiments/controlled_v3.json").read_text())
    c = d["cifar32"]
    bars = [("seed", c["seed"]), ("width\n512→64", c["width 64"]), ("width\n512→32", c["width 32"]),
            ("architecture\nViT→ResNet", c["architecture (ResNet-18)"]),
            ("data\n(disjoint)", c["data (classes 50-99)"]), ("objective\n(MAE)", c["objective (MAE)"])]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.35, 1]})
    colors = ["#2e8b57", "#8fbc8f", "#8fbc8f", "#b0b0b0", "#c0504d", "#c0504d"]
    for x, ((_, s), col) in enumerate(zip(bars, colors, strict=True)):
        m, (lo, hi) = s[KEY]["mean"], s[KEY]["ci95"]
        ax1.bar(x, m, color=col, width=0.7, yerr=[[m - lo], [hi - m]], capsize=2, error_kw={"lw": 0.8})
        ax1.text(x, m + 0.03, f"{m:.2f}", ha="center", fontsize=7)
    ax1.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=6.5)
    ax1.set_ylabel(r"$\tau$ to reference encoder")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("(a)", fontsize=8, loc="left")

    def curve(points: dict) -> tuple[list, list, list, list]:
        xs, ys, lo, hi = [], [], [], []
        for w in ("100", "74", "50", "26", "0"):
            s = points[w][KEY]
            xs.append(int(w))
            ys.append(s["mean"])
            lo.append(s["mean"] - s["min"])
            hi.append(s["max"] - s["mean"])
        return xs, ys, lo, hi

    o = d["overlap"]
    kw = {"lw": 1.5, "ms": 4, "capsize": 2, "elinewidth": 0.8}
    for name, fmt, col, label in (("sup ViT CIFAR", "o-", "#2e8b57", "sup. ViT, CIFAR-100"),
                                  ("sup ResNet-18 CIFAR", "^-", "#c0504d", "sup. ResNet-18, CIFAR-100"),
                                  ("SimCLR ResNet-18 CIFAR", "D-", "#8064a2", "SimCLR ResNet-18, CIFAR-100")):
        xs, ys, lo, hi = curve(o[name])
        ax2.errorbar(xs, ys, yerr=[lo, hi], fmt=fmt, color=col, label=label, **kw)
    xs, ys, _, _ = curve(o["sup ViT Tiny-ImageNet (1 seed)"])
    ax2.plot(xs, ys, "s--", color="#3b6fb0", lw=1.5, ms=4, label="sup. ViT, Tiny-ImageNet (1 seed)")
    ax2.set_xlabel("shared training classes (%)")
    ax2.set_ylabel(r"$\tau$ to reference encoder")
    ax2.set_ylim(0.2, 1.02)
    ax2.legend(frameon=False, fontsize=6, loc="lower right")
    ax2.set_title("(b)", fontsize=8, loc="left")
    fig.tight_layout()
    out = ROOT / "paper/figures/fig_validation.pdf"
    fig.savefig(out, bbox_inches="tight")
    # Many venues accept Type-1 fonts only; matplotlib embeds Type 3, so convert text to outlines.
    subprocess.run(["bash", str(ROOT / "scripts/figures/outline_fonts.sh"), str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
