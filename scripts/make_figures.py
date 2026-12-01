"""Model-result figures for the README (run after scripts/train.py).

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alphadefect.pipeline import engineer_features  # noqa: E402

FIG = ROOT / "docs" / "figures"
OUT = ROOT / "outputs"
FIG.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b4b3ad"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})
NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "rf": "Random forest", "et": "Extra trees"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def main():
    y = np.load(OUT / "y_train.npy")
    oof = pd.read_csv(OUT / "oof_models.csv")
    blend = np.load(OUT / "oof_blend.npy")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())

    # 1. Precision-recall: blend highlighted, base models in gray
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for name in oof.columns:
        p, r, _ = precision_recall_curve(y, oof[name])
        ax.plot(r, p, color=GRAY, lw=1)
    p, r, _ = precision_recall_curve(y, blend)
    ap = average_precision_score(y, blend)
    ax.plot(r, p, color=BLUE, lw=2.2)
    ax.axhline(y.mean(), color=INK2, lw=1, ls=":")
    ax.text(0.02, y.mean() + 0.015, f"no-skill baseline ({y.mean():.1%} defects)", ha="left",
            fontsize=8.5, color=INK2)
    ax.text(0.30, 0.83, f"Rank-averaged ensemble\nPR-AUC {ap:.3f}", color=INK, fontsize=9.5, fontweight="bold")
    ax.text(0.62, 0.50, "5 base models\n(PR-AUC {:.2f}-{:.2f})".format(min(metrics["oof_pr_auc"].values()),
                                                                     max(metrics["oof_pr_auc"].values())),
            color=INK2, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (share of defective coils caught)")
    ax.set_ylabel("Precision")
    ax.set_title("Out-of-fold precision-recall, 5-fold CV")
    save(fig, "model_pr_curve.png")

    # 2. SHAP feature importance (selection stage)
    shap = pd.read_csv(OUT / "shap_importance.csv").head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(shap["feature"], shap["shap"], color=BLUE, height=0.65)
    ax.set_xlabel("Mean |SHAP value| (XGBoost, tree-path-dependent)")
    ax.set_title("Top 20 features after physics feature engineering")
    ax.grid(axis="y", visible=False)
    save(fig, "shap_top20.png")

    # 3. Physics signals: defect vs normal coils (original labelled training data)
    raw = pd.read_csv(ROOT / "data" / "train_original.csv")
    fe = engineer_features(raw)
    panels = [("X41", "X41 - friction proxy"), ("X36", "X36 - stand torque"),
              ("draft_ratio_stand_2", "Stand-2 draft ratio"), ("X35", "X35 - stand power")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (col, label) in zip(axes, panels):
        vals = fe[col].replace([np.inf, -np.inf], np.nan)
        lo, hi = vals.quantile([0.01, 0.99])
        bins = np.linspace(lo, hi, 30)
        ax.hist(vals[fe["Y"] == 0].clip(lo, hi), bins=bins, density=True, color=BLUE, alpha=0.55,
                label="Normal coils")
        ax.hist(vals[fe["Y"] == 1].clip(lo, hi), bins=bins, density=True, histtype="step", lw=2,
                color=ORANGE, label="Defective coils")
        ax.set_title(label, fontsize=10.5)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Where defective coils differ (training data, density per class)", x=0.01, ha="left",
                 fontweight="bold", color=INK, fontsize=12)
    save(fig, "physics_signals_by_class.png")

    # 4. Test-set score distribution and the operating threshold
    tb = pd.read_csv(OUT / "test_blend_cv.csv")
    thr = np.sort(tb["blend"].values)[::-1][209]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(tb["blend"], bins=30, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.axvline(thr, color=INK, lw=1.2, ls="--")
    ax.text(thr + 0.01, ax.get_ylim()[1] * 0.92, "flag threshold\n(top 210 of 339)", fontsize=9, color=INK)
    ax.set_xlabel("Ensemble defect score (rank average)")
    ax.set_ylabel("Test coils")
    ax.set_title("Defect scores on the 339 test coils")
    ax.grid(axis="x", visible=False)
    save(fig, "test_score_distribution.png")


if __name__ == "__main__":
    main()
