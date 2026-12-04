"""Recompute every controlled contrast with the map-hierarchy quantities (v3 definitions).

For each encoder pair and both directions, map_hierarchy.directional() gives held-out R^2 of the
similarity map (orthogonal + isotropic scale) and the affine (ridge) map, variance-weighted
(primary) and uniform per-dimension (robustness). Pair values take the worse direction.
Reported per contrast: mean and min-max over pairs of tau_sim = R^2_sim / R^2_aff, R^2_sim and
R^2_aff, plus an encoder-level bootstrap 95% interval (seeds of each group are resampled; pairs of
an encoder with itself are dropped). Uses only saved features; no retraining.
Output: data/experiments/controlled_v3.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from map_hierarchy import DEV, directional  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "data/experiments"
OUT = EXP / "controlled_v3.json"
_cache: dict[str, torch.Tensor] = {}


def feat(rel: str) -> torch.Tensor:
    if rel not in _cache:
        x = torch.load(EXP / rel, weights_only=False)
        x = x["features"] if isinstance(x, dict) else x
        _cache[rel] = x.float().to(DEV)
    return _cache[rel]


def pair_value(a: str, b: str) -> dict:
    fa, fb = feat(a), feat(b)
    ab, ba = directional(fa, fb), directional(fb, fa)
    out = {}
    for scorer in ("weighted", "uniform"):
        for m in ("sim", "aff", "orth", "tau_sim"):
            out[f"{scorer}_{m}"] = round(min(ab[scorer][m], ba[scorer][m]), 4)
    return out


def summarize(groups_a: list[str], groups_b: list[str] | None, rows: list[dict], key: str,
              rng: np.random.Generator) -> dict:
    """Mean, range, and encoder-level bootstrap CI of `key` over the pair rows."""
    vals = np.array([r[key] for r in rows])
    lut = {(r["a"], r["b"]): r[key] for r in rows}
    boots = []
    for _ in range(2000):
        sa = rng.choice(groups_a, len(groups_a))
        sb = sa if groups_b is None else rng.choice(groups_b, len(groups_b))
        v = [lut.get((x, y), lut.get((y, x))) for x in sa for y in sb if x != y]
        v = [u for u in v if u is not None]
        if v:
            boots.append(float(np.mean(v)))
    return {"mean": round(float(vals.mean()), 4), "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}


def contrast(groups_a: list[str], groups_b: list[str] | None, rng: np.random.Generator) -> dict:
    if groups_b is None:
        pairs = [(groups_a[i], groups_a[j]) for i in range(len(groups_a)) for j in range(i + 1, len(groups_a))]
    else:
        pairs = [(a, b) for a in groups_a for b in groups_b]
    rows = [{"a": a, "b": b, **pair_value(a, b)} for a, b in pairs]
    res: dict = {"n_pairs": len(rows), "pairs": rows}
    for key in ("weighted_tau_sim", "weighted_sim", "weighted_aff", "uniform_tau_sim"):
        res[key] = summarize(groups_a, groups_b, rows, key, rng)
    return res


def main() -> None:
    rng = np.random.default_rng(0)
    S, C = "min_tier_feats_strong", "seed_ci_feats"
    b0 = [f"{S}/B0.pt", f"{S}/seed1.pt", f"{C}/B0_s2.pt"]

    def grp(name: str) -> list[str]:
        return [f"{S}/{name}.pt", f"{C}/{name}_s1.pt", f"{C}/{name}_s2.pt"]

    res: dict = {"cifar32": {}, "overlap": {}, "tin64": {}, "tin64_arch2": {}, "food128": {}, "in1k": {}}
    # CIFAR-100 32x32 one-factor contrasts (supervised ViT reference)
    res["cifar32"]["seed"] = contrast(b0, None, rng)
    for name, g in (("data (classes 50-99)", "D2"), ("objective (MAE)", "MAE"), ("architecture (ResNet-18)", "ResNet"),
                    ("width 64", "w64"), ("width 32", "w32")):
        res["cifar32"][name] = contrast(b0, grp(g), rng)
    for name, g in (("ResNet-18 seeds", "ResNet"), ("width 64 seeds", "w64"), ("width 32 seeds", "w32"),
                    ("disjoint-class seeds", "D2"), ("MAE seeds", "MAE")):
        res["cifar32"][name] = contrast(grp(g), None, rng)
    # Shared-data curves
    vit_ref = b0[:2]
    res["overlap"]["sup ViT CIFAR"] = {"100": contrast(b0, None, rng)}
    for w in (74, 50, 26):
        res["overlap"]["sup ViT CIFAR"][str(w)] = contrast(
            vit_ref, [f"overlap_feats/ov{w}.pt", f"overlap_feats/ov{w}_s1.pt", f"overlap_feats/ov{w}_s2.pt"], rng)
    res["overlap"]["sup ViT CIFAR"]["0"] = contrast(vit_ref, grp("D2"), rng)
    for tag, label in (("sup_r18", "sup ResNet-18 CIFAR"), ("simclr_v2", "SimCLR ResNet-18 CIFAR")):
        d = f"overlap_{tag}_feats"
        refs = [f"{d}/ref_s0.pt", f"{d}/ref_s1.pt"]
        res["overlap"][label] = {"100": contrast(refs, None, rng)}
        for w in (74, 50, 26, 0):
            res["overlap"][label][str(w)] = contrast(
                refs, [f"{d}/ov{w}.pt", f"{d}/ov{w}_s1.pt", f"{d}/ov{w}_s2.pt"], rng)
    d = "overlap_sup_r18_strongaug_feats"
    res["overlap"]["sup ResNet-18 strong aug"] = {
        "100": contrast([f"{d}/ref_s0.pt", f"{d}/ref_s1.pt"], None, rng),
        "0": contrast([f"{d}/ref_s0.pt", f"{d}/ref_s1.pt"], [f"{d}/ov0.pt", f"{d}/ov0_s1.pt", f"{d}/ov0_s2.pt"], rng)}
    d = "overlap_tin_feats"
    res["overlap"]["sup ViT Tiny-ImageNet (1 seed)"] = {"100": contrast([f"{d}/ref_s0.pt", f"{d}/ref_s1.pt"], None, rng)}
    for w in (74, 50, 26, 0):
        res["overlap"]["sup ViT Tiny-ImageNet (1 seed)"][str(w)] = contrast([f"{d}/ref_s0.pt"], [f"{d}/ov{w}.pt"], rng)
    # Tiny-ImageNet 64x64
    t = "tin64_factorial_feats"
    ref = [f"{t}/ref_s{i}.pt" for i in range(3)]
    res["tin64"]["seed"] = contrast(ref, None, rng)
    for name, g in (("data (classes 100-199)", "data"), ("objective (SimCLR)", "obj"), ("architecture (ViT-S/8)", "arch")):
        gg = [f"{t}/{g}_s{i}.pt" for i in range(3)]
        res["tin64"][name] = contrast(ref, gg, rng)
        res["tin64"][f"{name} seeds"] = contrast(gg, None, rng)
    t = "tin64_arch2_feats"
    ar = {a: [f"{t}/{a}_s{i}.pt" for i in range(3)] for a in ("r50", "cnx", "vit")}
    for a in ar:
        res["tin64_arch2"][f"{a} seeds"] = contrast(ar[a], None, rng)
    for a, b in (("r50", "cnx"), ("r50", "vit"), ("cnx", "vit")):
        res["tin64_arch2"][f"{a} vs {b}"] = contrast(ar[a], ar[b], rng)
    # Food-101 128x128
    t = "food128_feats"
    fd = {g: [f"{t}/{g}_s{i}.pt" for i in range(3)] for g in ("ref", "half", "data")}
    res["food128"]["seed"] = contrast(fd["ref"], None, rng)
    res["food128"]["50% shared"] = contrast(fd["ref"], fd["half"], rng)
    res["food128"]["disjoint"] = contrast(fd["ref"], fd["data"], rng)
    res["food128"]["half seeds"] = contrast(fd["half"], None, rng)
    res["food128"]["disjoint seeds"] = contrast(fd["data"], None, rng)
    # Public ImageNet-1k checkpoints (pair lists from the original tests)
    arch = json.loads((EXP / "in1k_arch_test.json").read_text())["pairs"]
    rows = [{"a": p["a"], "b": p["b"], "same_arch": p["same_arch"], "arch_a": p["arch_a"], "arch_b": p["arch_b"],
             **pair_value(f"in1k_arch_feats/{p['a']}.pt", f"in1k_arch_feats/{p['b']}.pt")} for p in arch]
    res["in1k"]["arch_pairs"] = rows
    fac = json.loads((EXP / "in1k_factor_test.json").read_text())["pairs"]
    res["in1k"]["factor_pairs"] = [{"group": p["group"], "a": p["a"], "b": p["b"],
                                    **pair_value(f"in1k_arch_feats/{p['a']}.pt", f"in1k_arch_feats/{p['b']}.pt")}
                                   for p in fac]
    OUT.write_text(json.dumps(res, indent=1))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
