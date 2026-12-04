"""Check the CKA / similarity-map identity on the vision atlas.

For centered X (n x d_X), Y (n x d_Y) with d_X <= d_Y, the in-sample variance-weighted R^2 of the
similarity map (Procrustes rotation Q = U V^T of C = X^T Y, scale s = tr(Q^T C) / ||X||_F^2) is
    R2_sim = ||C||_*^2 / (||X||_F^2 ||Y||_F^2) = CKA * r_eff(C) / sqrt(PR(X) PR(Y)),
with r_eff(C) = ||C||_*^2 / ||C||_F^2 (effective rank of the cross-covariance) and PR the
participation ratio (tr S)^2 / ||S||_F^2 of each covariance. For every atlas direction with
d_X <= d_Y this script computes both sides on all 5,000 probes, the factor F = r_eff / sqrt(PR_X PR_Y),
and how well CKA * F predicts the held-out R2_sim stored in map_hierarchy_atlas.json.
Output: data/experiments/theory_identity_atlas.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from compute_alignment_atlas import load_features  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def quantities(x: torch.Tensor, y: torch.Tensor) -> dict:
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    c = x.T @ y
    sv = torch.linalg.svdvals(c)
    nuc, fro2 = sv.sum().item(), (sv**2).sum().item()
    sx, sy = x.T @ x, y.T @ y
    trx, try_ = torch.trace(sx).item(), torch.trace(sy).item()
    nx, ny = torch.linalg.matrix_norm(sx).item(), torch.linalg.matrix_norm(sy).item()
    cka = fro2 / (nx * ny)
    pr_x, pr_y = trx**2 / nx**2, try_**2 / ny**2
    r_eff = nuc**2 / fro2
    u, _, vh = torch.linalg.svd(c, full_matrices=False)
    q = u @ vh
    s = torch.trace(q.T @ c).item() / trx
    r2_direct = 1 - ((y - s * x @ q) ** 2).sum().item() / try_
    r2_sim = nuc**2 / (trx * try_)
    kappa = float(np.sqrt(trx / try_))
    r2_orth_direct = 1 - ((y - x @ q) ** 2).sum().item() / try_
    return {"cka": cka, "pr_x": pr_x, "pr_y": pr_y, "r_eff": r_eff,
            "factor": r_eff / np.sqrt(pr_x * pr_y), "r2_identity": r2_sim,
            "r2_direct": r2_direct, "kappa": kappa,
            "r2_orth_identity": r2_sim - (kappa - np.sqrt(r2_sim)) ** 2,
            "r2_orth_direct": r2_orth_direct}


def main() -> None:
    models = load_features(ROOT / "data/features")
    mh = {r["key"]: r for r in json.loads((ROOT / "data/experiments/map_hierarchy_atlas.json").read_text())["pairs"]}
    rows = []
    for key, rec in mh.items():
        a, b = (t.strip() for t in key.split("<->"))
        for d, (src, tgt) in (("a_to_b", (a, b)), ("b_to_a", (b, a))):
            x = models[src]["features"].double().to(DEV)
            y = models[tgt]["features"].double().to(DEV)
            if x.shape[1] > y.shape[1]:
                continue
            q = quantities(x, y)
            q.update({"pair": key, "dir": d, "r2_sim_heldout": rec[d]["weighted"]["sim"]})
            rows.append(q)
    err = max(abs(r["r2_identity"] - r["r2_direct"]) for r in rows)
    err_orth = max(abs(r["r2_orth_identity"] - r["r2_orth_direct"]) for r in rows)
    old = {r["key"]: r for r in json.loads((ROOT / "data/experiments/transport_map_classes.json").read_text())["pairs"]}
    flagged = {k for k, r in old.items() if r["s_global"] > 0.55 and r["pair_tau"] < 0.2}
    fl = [r for r in rows if r["pair"] in flagged]
    failing = {k: ("a_to_b" if old[k]["a_to_b"]["tau"] <= old[k]["b_to_a"]["tau"] else "b_to_a") for k in flagged}
    ff = [r for r in rows if r["pair"] in flagged and r["dir"] == failing[r["pair"]]]
    gap_f = np.array([r["kappa"] - np.sqrt(r["r2_identity"]) for r in ff])
    # scale choice for d_X > d_Y: tr(Q^T C)/||X||^2 (used) vs tr(Q^T C)/||XQ||^2, held-out, same split as
    # latent.metrics.transport_compatibility
    gen_perm = torch.randperm(5000, generator=torch.Generator().manual_seed(42))
    tr_idx, te_idx = gen_perm[:4000].to(DEV), gen_perm[4000:].to(DEV)
    deltas = []
    for key in mh:
        a, b = (t.strip() for t in key.split("<->"))
        for src, tgt in ((a, b), (b, a)):
            x = models[src]["features"].double().to(DEV)
            y = models[tgt]["features"].double().to(DEV)
            if x.shape[1] <= y.shape[1]:
                continue
            xs, ys = x[tr_idx], y[tr_idx]
            mx, my = xs.mean(0, keepdim=True), ys.mean(0, keepdim=True)
            xc, yc = xs - mx, ys - my
            u, _, vh = torch.linalg.svd(xc.T @ yc, full_matrices=False)
            q = u @ vh
            c = torch.trace(q.T @ xc.T @ yc)
            yt = y[te_idx]
            tot = ((yt - yt.mean(0, keepdim=True)) ** 2).sum()
            r2 = []
            for sc in (c / (xc**2).sum(), c / ((xc @ q) ** 2).sum()):
                pred = sc * ((x[te_idx] - mx) @ q) + my
                r2.append(max(0.0, 1 - (((yt - pred) ** 2).sum() / tot).item()))
            deltas.append(r2[1] - r2[0])
    deltas = np.array(deltas)
    gap = np.array([r["kappa"] - np.sqrt(r["r2_identity"]) for r in fl])
    f = np.array([r["factor"] for r in rows])
    pred = np.array([r["cka"] * r["factor"] for r in rows])
    held = np.array([r["r2_sim_heldout"] for r in rows])
    cka = np.array([r["cka"] for r in rows])
    res = {"n_directions": len(rows), "max_abs_identity_error": err,
           "max_abs_orth_identity_error": err_orth,
           "flagged35_directions_with_dx_le_dy": len(fl),
           "flagged35_kappa_median": round(float(np.median([r["kappa"] for r in fl])), 3),
           "flagged35_sqrt_r2sim_median": round(float(np.median([np.sqrt(r["r2_identity"]) for r in fl])), 3),
           "flagged35_gap_median": round(float(np.median(gap)), 3),
           "flagged35_penalty_median": round(float(np.median(gap**2)), 3),
           "flagged35_r2_orth_insample_median": round(float(np.median([r["r2_orth_direct"] for r in fl])), 3),
           "flagged35_r2_sim_insample_median": round(float(np.median([r["r2_identity"] for r in fl])), 3),
           "flagged35_failing_dir_n": len(ff),
           "flagged35_failing_kappa_median": round(float(np.median([r["kappa"] for r in ff])), 3),
           "flagged35_failing_sqrt_r2sim_median": round(float(np.median([np.sqrt(r["r2_identity"]) for r in ff])), 3),
           "flagged35_failing_penalty_median": round(float(np.median(gap_f**2)), 3),
           "flagged35_failing_r2_orth_median": round(float(np.median([r["r2_orth_direct"] for r in ff])), 3),
           "flagged35_failing_r2_sim_median": round(float(np.median([r["r2_identity"] for r in ff])), 3),
           "kappa_range_all_dirs": [round(float(min(r["kappa"] for r in rows)), 2), round(float(max(r["kappa"] for r in rows)), 2)],
           "dx_gt_dy_n": int(len(deltas)),
           "dx_gt_dy_heldout_delta_median_abs": round(float(np.median(np.abs(deltas))), 4),
           "dx_gt_dy_heldout_delta_max_abs": round(float(np.max(np.abs(deltas))), 4),
           "dx_gt_dy_heldout_delta_range": [round(float(deltas.min()), 4), round(float(deltas.max()), 4)],
           "factor_quantiles": [round(float(v), 3) for v in np.quantile(f, [0, 0.1, 0.5, 0.9, 1])],
           "spearman_heldout_vs_cka": round(float(spearmanr(held, cka)[0]), 3),
           "spearman_heldout_vs_cka_times_factor": round(float(spearmanr(held, pred)[0]), 3),
           "median_abs_insample_minus_heldout": round(float(np.median(np.abs(pred - held))), 3),
           "rows": rows}
    out = ROOT / "data/experiments/theory_identity_atlas.json"
    out.write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "rows"})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
