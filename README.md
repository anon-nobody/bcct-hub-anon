# Supplementary code and data

Code, result files, and atlases for *What Makes Two Encoders Linearly Compatible? Dependence-Aware
Measurement and Controlled Evidence* (anonymous submission). Every number in the paper is read from
a JSON file in `data/` that the listed script writes.

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # metrics library (src/latent) + ruff, pytest
pip install -e ".[full]"         # + torchvision, timm/transformers, matplotlib (experiments, figures)
ruff check src/ tests/ scripts/
pytest                           # 65 tests
```

`requirements-pinned.txt` lists the exact versions used. Scripts locate the repository root from
their own path, so run them from anywhere.

## The six quantities (Section 3)

`src/latent/metrics/`: `bitrate.py` (R, Δ), `alignment.py` (S_local with permutation null, CKA,
λ), `transport.py` (τ: worst-direction ratio of held-out Procrustes R² to MLP R², 80/20 split;
TAI), `regime.py` (regime rule). One-pair report:

```bash
bcct-scorecard --model-features A.pt --ref-features B.pt --format markdown
```

## Where each result comes from

Transport is `τ = R²_sim / R²_aff` (similarity Procrustes over ridge, variance-weighted held-out R²,
worse direction), implemented as `latent.metrics.transport_compatibility`. The analysis scripts
read `data/atlas_v3.json` when run with `BCCT_ATLAS=data/atlas_v3.json BCCT_TAG=_v3`.

| Paper | Script | Result file (`data/`) |
|---|---|---|
| Map-class comparison (§3, §6) | `transport_map_classes.py` (with the MLP), `map_hierarchy.py` | `experiments/transport_map_classes.json`, `experiments/map_hierarchy_atlas.json` |
| Vision atlas, 190 pairs | `scripts/extract_features.py`, `scripts/compute_alignment_atlas.py`, `build_atlas_v3.py` | `atlas_v3.json` (previous ratio kept as `tau_orth_v2`) |
| Language atlas, 36 pairs | `scripts/llm_experiment.py`, `llm_atlas_v3.py` | `llm_atlas_v3.json` |
| Dyadic-robust regression, model bootstrap (§6) | `dyadic_regression.py`, `scripts/mixed_effects_analysis.py` | `experiments/dyadic_regression_v3.json`, `mixed_effects_analysis_v3.json` |
| Family vs. objective/recipe, held-out prediction | `B_deconfound.py`, `lineage_analysis.py`, `scripts/holdout_predictive_validation.py` | `experiments/{B_deconfound,lineage_analysis,holdout_validation}_v3.json` |
| All controlled contrasts and curves (§7, appendix) | `recompute_controlled_v3.py` (from saved features); training: `train_controlled.py`, `run_min_tier_strong.py`, `run_seed_ci.py`, `run_seed_ci_arch.py`, `run_data_overlap_seeds.py`, `run_data_overlap_tin.py`, `run_overlap_simclr_v2.py`, `run_tin64_factorial.py`, `run_tin64_arch2.py`, `run_food128_factorial.py`, `in1k_arch_test.py`, `in1k_factor_test.py` | `experiments/controlled_v3.json` |
| ImageNet-1k effective ranks | `in1k_effective_rank.py` | `experiments/in1k_effective_rank.json` |
| Downstream retrieval | `retrieval_190_diag.py` | `experiments/retrieval_full_atlas_diag_v3.json` |
| Robustness (STL-10, probe count, k, bitrate proxy, thresholds, scorer) | `robustness_v3.py` | `experiments/robustness_v3.json` |
| Theorem 1 check on the atlas | `theory_identity_atlas.py` | `experiments/theory_identity_atlas.json` |
| τ learning curve in N | `n_curve_v3.py` | `experiments/n_curve_v3.json` |
| Debiased (unbiased-HSIC) CKA | `debiased_cka_robustness.py` | `experiments/debiased_cka_robustness.json` |
| Figures | `scripts/figures/fig_mapclass.py`, `scripts/figures/fig_validation.py` | `paper/figures/fig_mapclass.pdf`, `fig_validation.pdf` |

Scripts without a directory are in `scripts/followup/`. Training scripts need the datasets
(CIFAR-100, Tiny-ImageNet, Food-101 via torchvision) under `data/`; raw images and extracted
feature tensors are not included in this archive because of size. Analysis scripts that only read
atlases or result JSONs run on CPU in minutes; the transport recomputations need the feature tensors.

## Data

For each model pair, `data/atlas_v3.json` lists S_local, S_global, λ, τ (both directions
and their minimum), R²_sim and R²_aff, TAI, Δ, and the regime label; per-model bitrate, effective
rank, family, and objective are under `models`.

## License

Apache 2.0 (`LICENSE`) for code, atlases, and result files. Pretrained checkpoints and datasets
keep their own licenses.
