"""Transport under three linear map classes for all 190 vision-atlas pairs, both directions.

For each direction A->B, on the same seeded 80/20 split that transport_linearity_score uses
(torch.manual_seed(42); randperm on the features' device), reports held-out per-dimension R^2
(clipped at 0, uniform mean, as in latent.metrics.transport) for
  orth        orthogonal Procrustes without scale (the atlas's linear map),
  orth_scaled orthogonal Procrustes with one isotropic scale factor (similarity transform),
  ridge       affine ridge regression; alpha chosen on a validation split carved from the
              training rows (last 20% of the training permutation), then refit on all training rows,
  mlp         the atlas MLP (via transport_linearity_score, 3,000 steps),
and the ratios tau_* = clip(R^2_map / R^2_mlp, 0, 1). The atlas tau for the same direction is
stored for a consistency check.

Usage: CUDA_VISIBLE_DEVICES=k SHARD=i NSHARD=4 python transport_map_classes.py   (writes a shard)
       python transport_map_classes.py merge                                    (writes the JSON)
Output: data/experiments/transport_map_classes.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compute_alignment_atlas import load_features  # noqa: E402

from latent.metrics.transport import _fit_procrustes, transport_linearity_score  # noqa: E402

OUT = ROOT / "data/experiments/transport_map_classes.json"
SHARDS = Path(os.environ.get("TMC_SHARDS", ROOT / "data/experiments/transport_map_classes_shards"))
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
SEED, TRAIN_RATIO = 42, 0.8
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def r2_uniform(target: torch.Tensor, pred: torch.Tensor) -> float:
    ss_res = ((target - pred) ** 2).sum(dim=0)
    ss_tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    if ss_tot.max() < 1e-10:
        return 1.0
    return (1.0 - ss_res / ss_tot.clamp(min=1e-10)).clamp(min=0.0).mean().item()


def ridge_fit(x: torch.Tensor, y: torch.Tensor, rel_alpha: float) -> torch.Tensor:
    """Ridge weights for centered x, y; alpha relative to the mean eigenvalue of x^T x."""
    xtx = x.T @ x
    lam = rel_alpha * torch.trace(xtx) / xtx.shape[0]
    return torch.linalg.solve(xtx + lam * torch.eye(xtx.shape[0], device=x.device, dtype=x.dtype), x.T @ y)


def linear_classes(src: torch.Tensor, tgt: torch.Tensor) -> dict:
    n = src.shape[0]
    n_train = int(n * TRAIN_RATIO)
    torch.manual_seed(SEED)
    perm = torch.randperm(n, device=src.device)
    tr, te = perm[:n_train], perm[n_train:]
    xs, ys, xt, yt = src[tr].double(), tgt[tr].double(), src[te].double(), tgt[te].double()
    mx, my = xs.mean(0, keepdim=True), ys.mean(0, keepdim=True)
    xc, yc = xs - mx, ys - my
    q = _fit_procrustes(xs, ys).double()
    orth = r2_uniform(yt, (xt - mx) @ q + my)
    # optimal isotropic scale for a fixed orthogonal map: s = tr(Q^T X^T Y) / ||X||_F^2
    s = (torch.trace(q.T @ xc.T @ yc) / (xc**2).sum()).item()
    orth_scaled = r2_uniform(yt, s * ((xt - mx) @ q) + my)
    # ridge: choose alpha on a validation split inside the training rows
    n_fit = int(n_train * 0.8)
    xf, yf, xv, yv = xs[:n_fit], ys[:n_fit], xs[n_fit:], ys[n_fit:]
    mfx, mfy = xf.mean(0, keepdim=True), yf.mean(0, keepdim=True)
    val = {a: r2_uniform(yv, (xv - mfx) @ ridge_fit(xf - mfx, yf - mfy, a) + mfy) for a in ALPHAS}
    alpha = max(val, key=val.get)
    ridge = r2_uniform(yt, (xt - mx) @ ridge_fit(xc, yc, alpha) + my)
    return {"orth": orth, "scale": s, "orth_scaled": orth_scaled, "ridge": ridge, "ridge_alpha": alpha}


def ratio(num: float, den: float) -> float:
    return 0.0 if den < 1e-10 else min(1.0, max(0.0, num / den))


def run_shard(shard: int, nshard: int) -> None:
    SHARDS.mkdir(parents=True, exist_ok=True)
    out = SHARDS / f"shard{shard}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.read_text().splitlines() if line.strip()}
    models = load_features(ROOT / "data/features")
    atlas = json.loads((ROOT / "data/atlas.json").read_text())["pairwise"]
    keys = sorted(atlas)
    for idx, key in enumerate(keys):
        if idx % nshard != shard or key in done:
            continue
        a, b = (x.strip() for x in key.split("<->"))
        fa, fb = models[a]["features"], models[b]["features"]
        n = min(fa.shape[0], fb.shape[0])
        fa, fb = fa[:n].float().to(DEV), fb[:n].float().to(DEV)
        rec = {"key": key, "s_global": atlas[key]["s_global"], "atlas_tau": atlas[key]["tau"],
               "atlas_tau_a_to_b": atlas[key]["tau_a_to_b"], "atlas_tau_b_to_a": atlas[key]["tau_b_to_a"]}
        for name, (src, tgt) in {"a_to_b": (fa, fb), "b_to_a": (fb, fa)}.items():
            t = transport_linearity_score(src, tgt, mlp_steps=3000, seed=SEED)
            lin = linear_classes(src, tgt)
            rec[name] = {**lin, "orth_tls": t.perf_linear, "mlp": t.perf_best, "tau": t.tau,
                         "tau_scaled": ratio(lin["orth_scaled"], t.perf_best),
                         "tau_ridge": ratio(lin["ridge"], t.perf_best)}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{shard}] {key}: tau {rec['a_to_b']['tau']:.3f}/{rec['b_to_a']['tau']:.3f} "
              f"(atlas {rec['atlas_tau_a_to_b']:.3f}/{rec['atlas_tau_b_to_a']:.3f})", flush=True)


def merge() -> None:
    recs = [json.loads(line) for p in sorted(SHARDS.glob("shard*.jsonl"))
            for line in p.read_text().splitlines() if line.strip()]
    recs.sort(key=lambda r: r["key"])
    for r in recs:
        for m in ("tau", "tau_scaled", "tau_ridge"):
            r[f"pair_{m}"] = min(r["a_to_b"][m], r["b_to_a"][m])
    hi = [r for r in recs if r["s_global"] > 0.55]
    summ = {"n_pairs": len(recs), "n_high_cka": len(hi)}
    for m in ("tau", "tau_scaled", "tau_ridge"):
        summ[f"{m}_lt_0.2_all"] = sum(r[f"pair_{m}"] < 0.2 for r in recs)
        summ[f"{m}_lt_0.2_high_cka"] = sum(r[f"pair_{m}"] < 0.2 for r in hi)
        summ[f"{m}_ge_0.5_all"] = sum(r[f"pair_{m}"] >= 0.5 for r in recs)
    summ["max_abs_tau_vs_atlas"] = max(
        max(abs(r["a_to_b"]["tau"] - r["atlas_tau_a_to_b"]), abs(r["b_to_a"]["tau"] - r["atlas_tau_b_to_a"]))
        for r in recs)
    OUT.write_text(json.dumps({"summary": summ, "pairs": recs}, indent=1))
    print(json.dumps(summ, indent=1))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    else:
        run_shard(int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1")))
