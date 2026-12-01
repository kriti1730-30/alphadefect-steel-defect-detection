# AlphaDefect: Physics-Informed Defect Detection for Hot-Rolled Steel

**Tata Steel AI Hackathon · Alpha Defect Detection**

AlphaDefect predicts whether a hot-rolled steel coil will show the *alpha defect* (a fracture or
shape rejection) from 49 anonymised hot-strip-mill sensors. Instead of treating the sensors as a
black box, the pipeline decodes them into rolling physics: inter-stand draft ratios, mass-flow
continuity, friction (bite) loss, torque and power collapse, and looper tension. It then feeds
those features to a five-model tree ensemble.

| | |
|---|---|
| **Live demo** | [huggingface.co/spaces/kritik2430/alphadefect-steel-defect-detection](https://huggingface.co/spaces/kritik2430/alphadefect-steel-defect-detection) |
| **Model** | [huggingface.co/kritik2430/alphadefect-steel-defect-detection](https://huggingface.co/kritik2430/alphadefect-steel-defect-detection) (6.7 MB, also in [`models/`](models)) |
| **Out-of-fold PR-AUC** | **0.451** ensemble (0.40–0.43 per model; 5.1 % of coils are defective) |
| **Out-of-fold ROC-AUC** | **0.895** |

![Precision-recall](docs/figures/model_pr_curve.png)

---

## Contents
1. [The problem](#the-problem)
2. [Approach](#approach)
3. [Results](#results)
4. [Use the model](#use-the-model)
5. [Reproduce](#reproduce)
6. [Repository structure](#repository-structure)
7. [Exploratory analysis](#exploratory-analysis)

## The problem
Each row is one coil from a hot strip mill: reheating and finishing temperatures, six finishing
stands (speeds, exit thicknesses, torques, power), and friction and shape profiles, all anonymised
as `X1`…`X49`. The target `Y` marks the alpha defect. Only 66 of the 1,352 labelled coils (4.9 %)
are defective, so the task is highly imbalanced.

## Approach
Full write-up: [`docs/approach_and_methodology.md`](docs/approach_and_methodology.md). Final pipeline:
[`notebooks/Final_Pipeline_Physics_v6_Corrected.ipynb`](notebooks/Final_Pipeline_Physics_v6_Corrected.ipynb).

1. **Physics features** (~170): the anonymised sensors were mapped to mill physics. X17/X18 are
   the dropout and finish temperatures, X28–X33 the F1–F6 stand speeds, X23–X27 the exit
   thicknesses, X34–X38 torque and power, X41–X49 the friction and shape profiles. From these the
   pipeline builds per-stand statistics and draft ratios, mass-flow per stand and its deviation,
   friction and bite-angle proxies, torque/power interactions and looper-tension mismatch.
2. **Preprocessing:** KNN imputation, 1–99 % winsorising, a quantile-normal transform for skewed
   features and robust scaling.
3. **Selection:** the top 50 features by mean |SHAP| from an XGBoost model, plus a short list of
   physics features that are always kept.
   *Note on the final run:* the pseudo-labelled training file already contained the engineered
   columns, so the notebook's candidate list (`all_feats`) kept only the `X`-prefixed ones. That
   is 57 features: the 49 raw sensors plus 8 engineered ones (X13 stall, draft and interaction
   terms, and zero-flags for X34–X37 and X42). The physics features still drive the EDA and
   these engineered terms. `scripts/train.py` reproduces this behaviour exactly.
4. **Transductive manifold features:** PCA, KMeans distances, IsolationForest and LOF scores
   fitted on training plus test coils, appended to the selected features.
5. **Ensemble:** LightGBM, XGBoost, CatBoost, random forest and extra trees, each 5-fold, with
   damped class weights instead of SMOTE. SMOTE interpolates between coils into physically
   impossible states and plateaued in validation.
6. **Blend:** rank averaging weighted by each model's out-of-fold PR-AUC.
7. **Pseudo-labelling:** three rounds added 67 confidently scored test coils to training
   (`final_pseudo_labeled_train.csv`).

## Results

| Model | LightGBM | XGBoost | CatBoost | Random forest | Extra trees | **Rank-averaged ensemble** |
|---|---|---|---|---|---|---|
| Out-of-fold PR-AUC | 0.427 | 0.417 | 0.425 | 0.405 | 0.410 | **0.451** |
| Out-of-fold ROC-AUC | 0.867 | 0.864 | 0.895 | 0.888 | 0.893 | **0.895** |

The no-skill PR-AUC is 0.051 (the defect rate). At the out-of-fold F1-optimal threshold the
ensemble catches 45 % of defective coils at 49 % precision.

Defective coils differ from normal ones on friction, torque, power and stand-2 draft (training data):

![Physics signals](docs/figures/physics_signals_by_class.png)

![SHAP top 20](docs/figures/shap_top20.png)

**Competition submission.** [`submissions/submission_v6_model_top210.csv`](submissions/submission_v6_model_top210.csv)
is the v6 pipeline's output: the 210 highest-scoring of the 339 test coils flagged (the test pool
is far more defect-rich than training).

![Test scores](docs/figures/test_score_distribution.png)

## Use the model
`models/alphadefect_model.joblib` is the full pipeline (preprocessing, selected features,
manifold, five refit models, calibrator) in one file.

```bash
git clone https://github.com/kriti1730-30/alphadefect-steel-defect-detection
cd alphadefect-steel-defect-detection
pip install -r requirements.txt
python scripts/predict.py --input examples/example_coils.csv --output scores.csv
python app.py          # the Gradio demo, locally
```

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from alphadefect import AlphaDefectModel

model = AlphaDefectModel.load("models")      # or AlphaDefectModel.from_hub()
model.predict(pd.read_csv("examples/example_coils.csv"))
#        CoilID  defect_score  defect_probability  defect_flag  p_lgbm  p_xgb  p_cat  p_rf  p_et
#  typical_normal        0.527               0.019            0  ...
#  typical_defective     0.989               0.765            1  ...
```

| Output | Meaning |
|---|---|
| `defect_score` | performance-weighted rank average of the five models; each model's probability is placed against its out-of-fold predictions on the training coils |
| `defect_probability` | `defect_score` calibrated with isotonic regression (out-of-fold, ~5 % base rate) |
| `defect_flag` | 1 when `defect_score` ≥ 0.946, the out-of-fold F1-optimal threshold |
| `p_lgbm` … `p_et` | each model's own probability (class-weighted, so not calibrated) |

Input: a table with columns `X1`…`X49` in the hackathon's units (`CoilID` optional).
`examples/example_coils.csv` holds the median normal and median defective coil.

The reusable model is refit on all 1,419 training coils. Its top 210 test coils overlap the
cross-validated competition ranking by 96.7 %.

## Reproduce
The hackathon data is not redistributed. Put the CSVs in [`data/`](data), then:

```bash
python scripts/train.py          # ~4 min: CV run + competition submission + reusable model
python scripts/make_figures.py
```

`scripts/train.py` follows the v6 notebook step by step, with one change: SHAP values come from
XGBoost's built-in TreeSHAP, the same algorithm, because `shap` cannot read XGBoost 3 models.

## Repository structure
```
├── app.py                          Gradio demo (also the Hugging Face Space)
├── src/alphadefect/                physics.py (feature engineering, verbatim from the notebook)
│                                   pipeline.py (fit/transform stages) · model.py (AlphaDefectModel)
├── scripts/                        train.py · predict.py · make_figures.py
├── models/                         alphadefect_model.joblib · metrics.json · example_coils.json
├── notebooks/                      Final_Pipeline_Physics_v6_Corrected.ipynb · eda/ (00–07)
├── submissions/                    submission_v6_model_top210.csv
├── examples/example_coils.csv
└── docs/                           approach_and_methodology.md · figures/
```

The `alphadefect` package, the scripts and the demo were added after the hackathon to make the
model reusable; the feature engineering and model settings are the competition code.

## Exploratory analysis
From the notebooks in [`notebooks/eda`](notebooks/eda):

| | |
|---|---|
| ![](docs/figures/hist_kde_grid.png) | ![](docs/figures/box_grid_by_class.png) |
| ![](docs/figures/corr_spearman.png) | ![](docs/figures/pca_scree.png) |
| ![](docs/figures/pr_curves_bakeoff.png) | ![](docs/figures/calibration_reliability_v11.png) |

## License
MIT. See [LICENSE](LICENSE).
