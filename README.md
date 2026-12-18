# Quality-Aware Multimodal Fusion Diagnostic

**Does a fusion model use quality scores to decide which modality to trust?** This diagnostic freezes the trained model and shuffles quality scores across held-out examples. The evidence and the set of available modalities stay fixed.

[**When Does Quality-Aware Multimodal Fusion Matter? A Leakage-Safe Diagnostic for Decision-Level Dependence**](https://www.isca-archive.org/interspeech_2026/moon26b_interspeech.html)

Jaden Moon, Arvind Pillai, Andrew Campbell · **INTERSPEECH 2026** · pp. 3842–3846

[Paper PDF](https://www.isca-archive.org/interspeech_2026/moon26b_interspeech.pdf) · [DOI](https://doi.org/10.21437/Interspeech.2026-2989) · [Installation](#installation) · [Smoke test](#smoke-test) · [Data contract](docs/data_contract.md) · [Citation](#citation)

**Shuffling the original quality scores barely changed balanced accuracy** on StressID or CMU-MOSEI. In a StressID positive control, shuffling scores designed to identify the correct expert reduced balanced accuracy by 34.6 percentage points.

## Installation

Use Python 3.10 or newer and Bash. Installation selects `scikit-learn>=1.3,<1.10` because the logistic regression experts use the `penalty` argument.

```bash
git clone https://github.com/jadenmoon27/quality-aware-fusion-diagnostic.git
cd quality-aware-fusion-diagnostic
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Smoke test

Run this from the repository root. No dataset download is required. **The script deletes and recreates its output directory on every run.** Keep `.smoke_out` for disposable test files.

```bash
bash scripts/smoke_test.sh .smoke_out
```

A successful run ends with `Smoke test completed: .smoke_out`. Open `.smoke_out/reports/latefusion_lr/latefusion_identifiability_LR-toy.csv` and compare `BA_cleanq`, `BA_broken_mean` and `delta_perm`.

The test creates 72 synthetic examples, trains logistic regression experts, verifies three permutations and runs late fusion on one fold. It checks the pipeline mechanics. The published results require the study data.

## How to read the diagnostic

1. **Clean-Q** pairs each held-out example with its own quality scores.
2. **Broken-Q** shuffles each modality’s scores only among test examples where that modality is present. Training rows, expert predictions and availability masks stay fixed.
3. **The permutation gap** is Clean-Q balanced accuracy minus mean Broken-Q balanced accuracy on fully observed test examples. A positive gap indicates that matching scores to examples helped the frozen model.

The paper reports these gaps as differences in balanced accuracy, measured on a 0–1 scale.

| Dataset | Quality signal and model | Mean gap |
| --- | --- | ---: |
| StressID | Original scores, logistic regression experts | −0.002 |
| StressID | Original scores, gradient boosting experts | −0.011 |
| StressID | Original scores, mixture of experts | −0.003 |
| CMU-MOSEI | Original scores, nearly all modalities present | +0.004 |
| StressID | Positive control with scores aligned to corruption | +0.071 |
| StressID | Positive control with scores aligned to expert correctness | +0.346 |

See [Tables 4–5 and Section 6.2](https://www.isca-archive.org/interspeech_2026/moon26b_interspeech.pdf#page=4) for variability and permutation tests. A near-zero gap describes aggregate performance for the tested model and scores. Individual predictions can still change.

## Data for the paper experiments

The repository excludes raw data, embeddings, study splits and paper outputs. The [data contract](docs/data_contract.md) defines the files and the [pipeline guide](docs/pipeline.md) describes the stages for both datasets.

### StressID

Start with prepared embeddings, subject-disjoint splits and quality scores scaled using each fold’s training data. Raw audio, video and physiology feature extraction is outside this release. The pipeline generates unimodal predictions from these inputs.

| Input | Contents |
| --- | --- |
| UNION `.npz` | One row per example, ordered by `ids`. Binary labels in `y` or `y2`, embeddings in `E_a`, `E_v`, `E_p` of shape `(N, d_m)`, and binary masks in `M_a`, `M_v`, `M_p` of shape `(N,)`. |
| `splits/seed_11/train_ids_fold0.npy` and `test_ids_fold0.npy` | Disjoint train and test IDs covering the UNION table. Repeat for each seed and fold. |
| `quality/seed_11/fold_0.npz` | UNION-aligned `Qa`, `Qv`, `Qp` arrays of shape `(N,)` or `(N, d)`, plus `ids` or `union_ids_hash`. Scores must be finite where present and exactly zero where missing. The loader also accepts `union_quality_Q_*_seed11_fold0.npz` in the seed directory. |

To reuse existing predictions, provide files such as `unimodal_preds/lr/seed_11/fold_0.npz`. Each file needs UNION-aligned `ids`, `y`, `train_mask`, `test_mask`, `p_a`, `p_v` and `p_p`. Use finite probabilities for present modalities and `NaN` for missing ones.

### CMU-MOSEI

Install the CMU Multimodal SDK separately to build inputs from its artifacts. The [CMU-MOSEI modules](src/qfd/mosei/) use language, audio and video, with embeddings `E_l/E_a/E_v`, masks `M_l/M_a/M_v` and scores `Ql/Qa/Qv`. Follow the [CMU-MOSEI steps](docs/pipeline.md#cmu-mosei) to prepare video-disjoint splits and run the diagnostic.

## StressID pipeline

Replace the first three paths with your prepared inputs. Use a fresh output directory to avoid overwriting predictions.

```bash
export UNION=path/to/new_fusion_table_union_y2_avp_v1_noQ.npz
export SPLITS=path/to/splits
export QUALITY=path/to/quality
export OUT=outputs/stressid
```

The [wrapper](scripts/run_stressid_pipeline.sh) trains logistic regression experts, generates permutations, computes expert competitiveness and evaluates late fusion and a mixture of experts across five seeds and five folds.

```bash
bash scripts/run_stressid_pipeline.sh
```

Reports appear under `$OUT/reports/`. To run individual stages or reuse existing files, use the commands below. The alignment check is an additional audit for seed 11, fold 0.

### Train experts and save their probabilities

```bash
python -m qfd.stressid.dump_unimodal_preds \
  --union_npz "$UNION" \
  --splits_dir "$SPLITS" \
  --out_root "$OUT/unimodal_preds" \
  --model lr \
  --seeds 11 22 33 44 55 \
  --folds 0 1 2 3 4 \
  --overwrite --write_summary_json
```

### Generate 200 Broken-Q permutations per fold

```bash
python -m qfd.stressid.precompute_brokenq \
  --union_npz "$UNION" \
  --splits_dir "$SPLITS" \
  --q_clean_root "$QUALITY" \
  --out_broken_root "$OUT/brokenQ_K200" \
  --seeds 11 22 33 44 55 \
  --folds 0 1 2 3 4 \
  --K 200 \
  --require_full_coverage
```

### Check the first permutation bank for alignment errors

```bash
python -m qfd.stressid.verify_brokenq_artifacts \
  --union_npz "$UNION" \
  --splits_dir "$SPLITS" \
  --q_clean_root "$QUALITY" \
  --q_broken_root "$OUT/brokenQ_K200" \
  --seed 11 --fold 0 \
  --require_full_coverage
```

### Evaluate quality-weighted late fusion

```bash
python -m qfd.stressid.late_fusion_identifiability \
  --family LR \
  --union_npz "$UNION" \
  --splits_dir "$SPLITS" \
  --preds_root "$OUT/unimodal_preds/lr" \
  --q_clean_root "$QUALITY" \
  --q_broken_root "$OUT/brokenQ_K200" \
  --seeds 11 22 33 44 55 \
  --folds 0 1 2 3 4 \
  --K 200 \
  --require_full_coverage \
  --out_dir "$OUT/reports/latefusion_lr" \
  --write_tex
```

### Evaluate the mixture of experts

```bash
python -m qfd.stressid.moe_identifiability \
  --family "MoE" \
  --union_npz "$UNION" \
  --splits_dir "$SPLITS" \
  --preds_root "$OUT/unimodal_preds/lr" \
  --q_clean_root "$QUALITY" \
  --q_broken_root "$OUT/brokenQ_K200" \
  --seeds 11 22 33 44 55 \
  --folds 0 1 2 3 4 \
  --K 200 \
  --require_full_coverage \
  --router_train_full_only_train \
  --out_dir "$OUT/reports/moe_lr" \
  --write_tex
```

## Positive controls

The [StressID modules](src/qfd/stressid/) include synthetic corruption and training-only loss prediction experiments. Use the controls to test the diagnostic’s sensitivity. Oracle comparisons use labels and serve only as upper bounds.

```bash
python -m qfd.stressid.precompute_qsyn_decisional_corruption --help
python -m qfd.stressid.decisional_corruption_qsyn --help
python -m qfd.stressid.precompute_qcal_loss_predictor --help
python -m qfd.stressid.sufficiency_qcal_loss_router --help
```

## Development

The [shared loaders](src/qfd/_shared/) enforce alignment and missingness rules. Additional [diagnostics](src/qfd/diagnostics/) explore links between quality and errors. Run the [unit tests](tests/) from the repository root.

```bash
python -m unittest discover -s tests
```

Keep datasets, splits, quality scores, predictions and generated reports out of Git. The [ignore rules](.gitignore) cover `*.npz`, `*.npy`, `data/`, `splits/`, `quality/`, `outputs/` and `paper_output/`.

## Citation

Use the [ISCA proceedings entry](https://www.isca-archive.org/interspeech_2026/moon26b_interspeech.html) or [CITATION.cff](CITATION.cff) to cite the paper.

```bibtex
@inproceedings{moon26b_interspeech,
  author    = {Jaden Moon and Arvind Pillai and Andrew Campbell},
  title     = {{When Does Quality-Aware Multimodal Fusion Matter? A Leakage-Safe Diagnostic for Decision-Level Dependence}},
  booktitle = {Interspeech 2026},
  year      = {2026},
  pages     = {3842--3846},
  doi       = {10.21437/Interspeech.2026-2989},
  issn      = {2958-1796}
}
```

## License

The [MIT License](LICENSE) covers this source code and documentation. External datasets, pretrained models, embeddings, SDKs and other third-party materials retain their own licenses and terms.
