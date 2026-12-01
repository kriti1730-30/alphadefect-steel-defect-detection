"""Train AlphaDefect end to end.

    python scripts/train.py

1. Reproduces the competition run of notebooks/Final_Pipeline_Physics_v6_Corrected.ipynb:
   SHAP feature selection, 5-fold x 5-model ensemble with the transductive manifold,
   performance-weighted rank averaging, top-210 submission.
2. Refits every model on all training coils and saves one reusable model
   (models/alphadefect_model.joblib) that scores new coils.

Inputs (not in the repository, see README): data/test.csv and
data/final_pseudo_labeled_train.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from alphadefect.model import RAW_FEATURES, AlphaDefectModel  # noqa: E402
from alphadefect.pipeline import (PhysicsPreprocessor, TransductiveManifold,  # noqa: E402
                                  engineer_features)

SEED, N_SPLITS, TOP_K = 42, 5, 210
MUST_KEEP = ["paris_law_DK_proxy", "alpha_case_risk", "power_ratio_F3_F1", "torque_tension_break",
             "max_looper_instability", "roll_wear_proxy", "profile_asymmetry",
             "CD_tension_loss_proxy", "X13_X35_interaction"]


def model_specs(spw: float):
    spw_damp = spw / 2.0
    return [
        ("lgbm", lambda n=2000: lgb.LGBMClassifier(n_estimators=n, learning_rate=0.02, max_depth=5, num_leaves=24,
                                                   min_child_samples=20, class_weight="balanced",
                                                   random_state=SEED, verbose=-1)),
        ("xgb", lambda n=2500: xgb.XGBClassifier(n_estimators=n, learning_rate=0.02, max_depth=5, min_child_weight=4,
                                                 subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw_damp,
                                                 random_state=SEED, n_jobs=-1)),
        ("cat", lambda n=1200: CatBoostClassifier(iterations=n, learning_rate=0.02, depth=5, l2_leaf_reg=5.0,
                                                  auto_class_weights="Balanced", random_seed=SEED, verbose=False)),
        ("rf", lambda n=1500: RandomForestClassifier(n_estimators=n, max_depth=6, min_samples_leaf=2,
                                                     class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
        ("et", lambda n=1500: ExtraTreesClassifier(n_estimators=n, max_depth=6, min_samples_leaf=2,
                                                   class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
    ]


def fit_model(name, model, Xtr, ytr, Xva=None, yva=None):
    """Fit exactly as the notebook does; returns the best iteration where one exists."""
    if Xva is None:
        model.fit(Xtr, ytr)
        return None
    if name == "lgbm":
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        return model.best_iteration_
    if name == "cat":
        model.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=False)  # use_best_model=True by default
        return model.get_best_iteration() + 1
    if name == "xgb":
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return None
    model.fit(Xtr, ytr)
    return None


def shap_selection(train_fe, feature_cols, all_feats, y):
    pre = PhysicsPreprocessor(feature_cols, all_feats)
    Xtr = pd.DataFrame(pre.fit_transform(train_fe), columns=pre.feats_)
    spw = float((y == 0).sum()) / max(1.0, float((y == 1).sum()))
    m = xgb.XGBClassifier(n_estimators=300, max_depth=5, scale_pos_weight=spw, random_state=SEED, n_jobs=-1)
    m.fit(Xtr, y)
    # XGBoost's built-in TreeSHAP (tree-path-dependent, raw margin) -- identical to
    # shap.TreeExplainer(m, feature_perturbation="tree_path_dependent"), which cannot
    # parse XGBoost>=3 models; the last column is the bias term.
    sv = m.get_booster().predict(xgb.DMatrix(Xtr), pred_contribs=True)[:, :-1]
    imp = pd.DataFrame({"feature": pre.feats_, "shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("shap", ascending=False).reset_index(drop=True)
    sel = imp.head(50)["feature"].tolist()
    sel += [f for f in MUST_KEEP if f in pre.feats_ and f not in sel]
    return sel, imp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    data_dir, model_dir, out_dir = Path(args.data_dir), Path(args.model_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "submissions").mkdir(exist_ok=True)
    t0 = time.time()

    # ---- Stage 1-2: data and features (as in the notebook's load_data/main)
    train = pd.read_csv(data_dir / "final_pseudo_labeled_train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    feature_cols = sorted(c for c in train.columns if c.startswith("X"))
    y = train["Y"].astype(int).values
    train_fe, test_fe = engineer_features(train), engineer_features(test)
    all_feats = feature_cols + [c for c in train_fe.columns if c not in train.columns and c != "Y"]
    print(f"train {train.shape}, test {test.shape}, positives {y.sum()}, candidate features {len(all_feats)}")

    # ---- Stage 3: SHAP selection
    sel_feats, shap_imp = shap_selection(train_fe, feature_cols, all_feats, y)
    shap_imp.to_csv(out_dir / "shap_importance.csv", index=False)
    print(f"selected {len(sel_feats)} features ({time.time()-t0:.0f}s)")

    # ---- Stage 4-5: 5-fold x 5-model CV ensemble (competition run)
    spw = float((y == 0).sum()) / max(1.0, float((y == 1).sum()))
    specs = model_specs(spw)
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    oof = {n: np.zeros(len(train_fe)) for n, _ in specs}
    test_cv = {n: np.zeros(len(test_fe)) for n, _ in specs}
    best_iters = {n: [] for n, _ in specs}
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_fe, y), start=1):
        pre = PhysicsPreprocessor(feature_cols, all_feats)
        Xtr_b = pre.fit_transform(train_fe.iloc[tr_idx])
        sel_idx = [pre.feats_.index(f) for f in sel_feats]
        Xva_b, Xte_b = pre.transform(train_fe.iloc[va_idx]), pre.transform(test_fe)
        man = TransductiveManifold().fit(Xtr_b[:, sel_idx], Xte_b[:, sel_idx])
        Xtr, Xva, Xte = (man.transform(Xtr_b[:, sel_idx]), man.transform(Xva_b[:, sel_idx]),
                         man.transform(Xte_b[:, sel_idx]))
        for name, build in specs:
            model = build()
            bi = fit_model(name, model, Xtr, y[tr_idx], Xva, y[va_idx])
            if bi is not None:
                best_iters[name].append(int(bi))
            oof[name][va_idx] = model.predict_proba(Xva)[:, 1]
            test_cv[name] += model.predict_proba(Xte)[:, 1] / N_SPLITS
        print(f"fold {fold} done ({time.time()-t0:.0f}s)")

    pr_auc = {n: float(average_precision_score(y, oof[n])) for n in oof}
    roc = {n: float(roc_auc_score(y, oof[n])) for n in oof}
    total = sum(pr_auc.values())
    weights = {n: pr_auc[n] / total for n in pr_auc}
    oof_blend = sum(weights[n] * rankdata(oof[n]) / len(oof[n]) for n in oof)
    test_blend = sum(weights[n] * rankdata(test_cv[n]) / len(test_cv[n]) for n in test_cv)
    for n in pr_auc:
        print(f"  {n:5s} OOF PR-AUC={pr_auc[n]:.4f}  ROC-AUC={roc[n]:.4f}")

    order = np.argsort(test_blend)[::-1]
    y_k = np.zeros(len(test_blend), dtype=int)
    y_k[order[:TOP_K]] = 1
    pd.DataFrame({"CoilID": test["CoilID"], "Y": y_k}).to_csv(
        ROOT / "submissions" / "submission_v6_model_top210.csv", index=False)
    np.save(out_dir / "oof_blend.npy", oof_blend)
    np.save(out_dir / "y_train.npy", y)
    pd.DataFrame(oof).to_csv(out_dir / "oof_models.csv", index=False)
    pd.DataFrame({"CoilID": test["CoilID"], "blend": test_blend}).to_csv(out_dir / "test_blend_cv.csv", index=False)

    # ---- Production refit on all coils
    pre = PhysicsPreprocessor(feature_cols, all_feats)
    Xtr_b = pre.fit_transform(train_fe)
    sel_idx = [pre.feats_.index(f) for f in sel_feats]
    Xte_b = pre.transform(test_fe)
    man = TransductiveManifold().fit(Xtr_b[:, sel_idx], Xte_b[:, sel_idx])
    Xtr, Xte = man.transform(Xtr_b[:, sel_idx]), man.transform(Xte_b[:, sel_idx])
    models = {}
    for name, build in specs:
        n_iter = int(round(np.mean(best_iters[name]))) if best_iters[name] else None
        model = build(n_iter) if n_iter else build()
        model.fit(Xtr, y) if name != "cat" else model.fit(Xtr, y, verbose=False)
        models[name] = model

    # Reference distribution = honest out-of-fold probabilities on the training
    # coils (~5% defective), so scores mean the same thing for any new coil.
    ref = {name: np.sort(oof[name]) for name in oof}
    prec, rec, thr = precision_recall_curve(y, oof_blend)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    best = int(np.argmax(f1))
    threshold = float(thr[best])
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof_blend, y)

    raw_stats = {c: {"median": float(train[c].median()), "p01": float(train[c].quantile(0.01)),
                     "p99": float(train[c].quantile(0.99))} for c in RAW_FEATURES}
    bundle = AlphaDefectModel(preprocessor=pre, selected_idx=sel_idx, manifold=man, models=models,
                              weights=weights, reference_scores=ref, threshold=threshold,
                              calibrator=calibrator,
                              meta={"selected_features": sel_feats, "raw_feature_stats": raw_stats})
    bundle.save(model_dir)
    prod = bundle.predict(test)
    agree = len(set(order[:TOP_K]) & set(np.argsort(prod["defect_score"].values)[::-1][:TOP_K])) / TOP_K

    metrics = {
        "pipeline": "Final_Pipeline_Physics_v6_Corrected (physics features + SHAP top-50 + transductive manifold)",
        "train_rows": int(len(train)), "train_positives": int(y.sum()), "test_rows": int(len(test)),
        "selected_features": len(sel_feats),
        "oof_pr_auc": {k: round(v, 4) for k, v in pr_auc.items()},
        "oof_roc_auc": {k: round(v, 4) for k, v in roc.items()},
        "blend_weights": {k: round(v, 4) for k, v in weights.items()},
        "oof_blend_pr_auc": round(float(average_precision_score(y, oof_blend)), 4),
        "oof_blend_roc_auc": round(float(roc_auc_score(y, oof_blend)), 4),
        "refit_iterations": {k: (int(round(np.mean(v))) if v else None) for k, v in best_iters.items()},
        "decision_threshold": round(threshold, 4),
        "threshold_rule": "maximises out-of-fold F1 on the training coils",
        "oof_at_threshold": {"precision": round(float(prec[best]), 4), "recall": round(float(rec[best]), 4),
                             "f1": round(float(f1[best]), 4)},
        "test_coils_flagged_by_refit_model": int(prod["defect_flag"].sum()),
        "competition_submission": f"top {TOP_K} of {len(test)} test coils by CV ensemble "
                                  "(submissions/submission_v6_model_top210.csv)",
        "refit_vs_cv_top210_overlap": round(agree, 4),
        "seconds": round(time.time() - t0, 1),
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
