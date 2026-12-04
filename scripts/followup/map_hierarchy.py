"""Transport under a hierarchy of linear map classes, scored two ways, for any set of feature pairs.

Map classes (fit on a seeded 80/20 split; centered by training means):
  orth   orthogonal Procrustes, no scale          (the previous atlas tau numerator)
  sim    orthogonal Procrustes + one isotropic scale (similarity transform)
  aff    ridge regression (affine); alpha chosen on a validation split inside the training rows
Scorers on the held-out rows:
  uniform   per-dimension R^2, clipped at 0, averaged uniformly over target dimensions
  weighted  total (variance-weighted) R^2 = 1 - ||Y - Yhat||_F^2 / ||Y - mean||_F^2, clipped at 0
Derived: tau_sim = clip(R2_sim / R2_aff, 0, 1) and tau_orth = clip(R2_orth / R2_aff, 0, 1) per scorer.
The module exposes `directional(src, tgt)`; run as a script it scores all 190 vision-atlas pairs:
Output: data/experiments/map_hierarchy_atlas.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SEED, TRAIN_RATIO = 42, 0.8
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def r2(target: torch.Tensor, pred: torch.Tensor, scorer: str) -> float:
    resid = ((target - pred) ** 2).sum(dim=0)
    total = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    if total.max() < 1e-12:
        return 1.0
    if scorer == "weighted":
        return max(0.0, 1.0 - (resid.sum() / total.sum()).item())
    return (1.0 - resid / total.clamp(min=1e-12)).clamp(min=0.0).mean().item()


def procrustes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    u, _, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vh


def ridge(x: torch.Tensor, y: torch.Tensor, rel_alpha: float) -> torch.Tensor:
    xtx = x.T @ x
    lam = rel_alpha * torch.trace(xtx) / xtx.shape[0]
    eye = torch.eye(xtx.shape[0], device=x.device, dtype=x.dtype)
    return torch.linalg.solve(xtx + lam * eye, x.T @ y)


def ratio(num: float, den: float) -> float:
    return 0.0 if den < 1e-10 else min(1.0, max(0.0, num / den))


@torch.no_grad()
def directional(src: torch.Tensor, tgt: torch.Tensor, seed: int = SEED) -> dict:
    """Map-class R^2 (both scorers) for src -> tgt on a seeded 80/20 split (CPU permutation)."""
    n = min(src.shape[0], tgt.shape[0])
    src, tgt = src[:n].double(), tgt[:n].double()
    n_train = int(n * TRAIN_RATIO)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).to(src.device)
    tr, te = perm[:n_train], perm[n_train:]
    xs, ys, xt, yt = src[tr], tgt[tr], src[te], tgt[te]
    mx, my = xs.mean(0, keepdim=True), ys.mean(0, keepdim=True)
    xc, yc = xs - mx, ys - my
    q = procrustes(xc, yc)
    s = (torch.trace(q.T @ xc.T @ yc) / (xc**2).sum()).item()
    n_fit = int(n_train * 0.8)
    xf, yf, xv, yv = xs[:n_fit], ys[:n_fit], xs[n_fit:], ys[n_fit:]
    mfx, mfy = xf.mean(0, keepdim=True), yf.mean(0, keepdim=True)
    val = {a: r2(yv, (xv - mfx) @ ridge(xf - mfx, yf - mfy, a) + mfy, "weighted") for a in ALPHAS}
    alpha = max(val, key=lambda a: val[a])
    preds = {"orth": (xt - mx) @ q + my, "sim": s * ((xt - mx) @ q) + my,
             "aff": (xt - mx) @ ridge(xc, yc, alpha) + my}
    out: dict = {"scale": s, "ridge_alpha": alpha,
                 "ridge_val_r2": {str(a): v for a, v in val.items()}}
    for scorer in ("uniform", "weighted"):
        r = {k: r2(yt, p, scorer) for k, p in preds.items()}
        out[scorer] = {**r, "tau_sim": ratio(r["sim"], r["aff"]), "tau_orth": ratio(r["orth"], r["aff"])}
    return out


def main() -> None:
    from compute_alignment_atlas import load_features

    models = load_features(ROOT / "data/features")
    atlas = json.loads((ROOT / "data/atlas.json").read_text())["pairwise"]
    recs = []
    for key in sorted(atlas):
        a, b = (x.strip() for x in key.split("<->"))
        fa = models[a]["features"].float().to(DEV)
        fb = models[b]["features"].float().to(DEV)
        rec = {"key": key, "s_global": atlas[key]["s_global"], "s_local": atlas[key]["s_local"],
               "old_tau": atlas[key]["tau"], "a_to_b": directional(fa, fb), "b_to_a": directional(fb, fa)}
        for scorer in ("uniform", "weighted"):
            for m in ("orth", "sim", "aff", "tau_sim", "tau_orth"):
                vals = [rec[d][scorer][m] for d in ("a_to_b", "b_to_a")]
                rec[f"{scorer}_{m}_min"] = min(vals)
        recs.append(rec)
        print(f"{key}: weighted sim/aff {rec['weighted_sim_min']:.3f}/{rec['weighted_aff_min']:.3f}", flush=True)
    hi = [r for r in recs if r["s_global"] > 0.55]
    summ: dict = {"n_pairs": len(recs), "n_high_cka": len(hi)}
    for scorer in ("uniform", "weighted"):
        for m in ("tau_orth", "tau_sim"):
            k = f"{scorer}_{m}_min"
            summ[f"{k}_lt_0.2_all"] = sum(r[k] < 0.2 for r in recs)
            summ[f"{k}_lt_0.2_high_cka"] = sum(r[k] < 0.2 for r in hi)
    out = ROOT / "data/experiments/map_hierarchy_atlas.json"
    out.write_text(json.dumps({"summary": summ, "pairs": recs}, indent=1))
    print(json.dumps(summ, indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
