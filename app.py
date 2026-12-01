"""AlphaDefect demo: score hot-rolled steel coils for the alpha defect.

Run locally:  python app.py   (uses models/ if present, else downloads from the Hugging Face Hub)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from alphadefect import RAW_FEATURES, AlphaDefectModel  # noqa: E402
from alphadefect.model import HUB_REPO_ID  # noqa: E402

MODEL_DIR = ROOT / "models"


def _load():
    if (MODEL_DIR / "alphadefect_model.joblib").exists():
        model = AlphaDefectModel.load(MODEL_DIR)
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
        examples = json.loads((MODEL_DIR / "example_coils.json").read_text())
    else:
        from huggingface_hub import hf_hub_download
        model = AlphaDefectModel.from_hub()
        metrics = json.loads(Path(hf_hub_download(HUB_REPO_ID, "metrics.json")).read_text())
        examples = json.loads(Path(hf_hub_download(HUB_REPO_ID, "example_coils.json")).read_text())
    return model, metrics, examples


MODEL, METRICS, EXAMPLES = _load()
STATS = MODEL.explain_inputs()
PRESETS = {"Typical normal coil": "typical_normal_coil", "Typical defective coil": "typical_defective_coil"}

# The sensors the model leans on most, plus the physics signals from the write-up.
SLIDERS = [
    ("X36", "X36 · stand torque"),
    ("X35", "X35 · stand power"),
    ("X41", "X41 · friction proxy"),
    ("X13", "X13"),
    ("X14", "X14"),
    ("X16", "X16"),
    ("X18", "X18 · finish rolling temperature"),
    ("X24", "X24 · stand-2 exit thickness"),
    ("X27", "X27 · stand-5 exit thickness"),
    ("X49", "X49 · edge/shape profile"),
]
MODEL_NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "rf": "Random forest", "et": "Extra trees"}


def _verdict_md(row: pd.Series) -> str:
    prob = row.get("defect_probability", float("nan"))
    flagged = int(row["defect_flag"]) == 1
    verdict = "**Flagged as likely defective**" if flagged else "**Not flagged**"
    return (f"### {verdict}\n"
            f"Defect probability (calibrated to a ~5% defect rate): **{prob:.1%}**  \n"
            f"Defect score: **{row['defect_score']:.3f}**, flag threshold {MODEL.threshold:.3f}")


def score_coil(preset: str, *values):
    coil = dict(EXAMPLES[PRESETS[preset]])
    for (col, _), v in zip(SLIDERS, values):
        coil[col] = float(v)
    res = MODEL.predict(pd.DataFrame([coil])).iloc[0]
    per_model = pd.DataFrame({
        "model": [MODEL_NAMES[k] for k in MODEL.models],
        "probability": [float(res[f"p_{k}"]) for k in MODEL.models],
    })
    return _verdict_md(res), per_model


def load_preset(preset: str):
    coil = EXAMPLES[PRESETS[preset]]
    return [gr.update(value=round(coil[col], 4)) for col, _ in SLIDERS]


def score_file(file):
    if file is None:
        raise gr.Error("Upload a CSV with columns X1..X49 (CoilID optional).")
    df = pd.read_csv(file.name if hasattr(file, "name") else file)
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise gr.Error(f"Missing columns: {', '.join(missing[:10])}")
    if len(df) > 5000:
        raise gr.Error("Please upload at most 5,000 coils per file.")
    res = MODEL.predict(df)
    out = Path(tempfile.mkdtemp()) / "alphadefect_scores.csv"
    res.to_csv(out, index=False)
    return res, str(out)


def template_csv():
    out = Path(tempfile.mkdtemp()) / "coil_template.csv"
    pd.DataFrame([{"CoilID": "normal_example", **EXAMPLES["typical_normal_coil"]},
                  {"CoilID": "defective_example", **EXAMPLES["typical_defective_coil"]}]).to_csv(out, index=False)
    return str(out)


cv = METRICS
with gr.Blocks(title="AlphaDefect", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# AlphaDefect: hot-strip-mill defect detection\n"
        "Physics-informed ensemble (LightGBM, XGBoost, CatBoost, random forest, extra trees) from the "
        "Tata Steel AI hackathon. It reads 49 anonymised mill sensors (temperatures, stand speeds, "
        "thicknesses, torque, power, friction and shape profiles), builds ~170 rolling-physics "
        "features and scores the risk of the alpha defect.\n\n"
        f"Out-of-fold PR-AUC **{cv['oof_blend_pr_auc']:.3f}** and ROC-AUC **{cv['oof_blend_roc_auc']:.3f}** "
        f"on {cv['train_rows']:,} coils ({cv['train_positives']} defective)."
    )
    with gr.Tab("What-if coil"):
        with gr.Row():
            with gr.Column(scale=3):
                preset = gr.Radio(list(PRESETS), value="Typical normal coil",
                                  label="Start from (median readings of each class)")
                sliders = []
                for col, label in SLIDERS:
                    st = STATS[col]
                    sliders.append(gr.Slider(minimum=round(st["p01"], 4), maximum=round(st["p99"], 4),
                                             value=round(EXAMPLES["typical_normal_coil"][col], 4),
                                             label=label))
                gr.Markdown("All other sensors stay at the preset's values.")
                btn = gr.Button("Score coil", variant="primary")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                bars = gr.BarPlot(x="model", y="probability", y_lim=[0, 1], label="Per-model probability",
                                  height=280)
        preset.change(load_preset, preset, sliders).then(score_coil, [preset, *sliders], [verdict, bars])
        btn.click(score_coil, [preset, *sliders], [verdict, bars])
        demo.load(score_coil, [preset, *sliders], [verdict, bars])

    with gr.Tab("Score a CSV"):
        gr.Markdown("Upload coils with columns `X1` … `X49` (and optionally `CoilID`). "
                    "You get a score, calibrated probability, flag and per-model probabilities for each coil.")
        with gr.Row():
            upload = gr.File(label="Coils CSV", file_types=[".csv"])
            tmpl_btn = gr.Button("Download a 2-row template")
            tmpl = gr.File(label="Template")
        run = gr.Button("Score file", variant="primary")
        table = gr.Dataframe(label="Scores", wrap=True)
        download = gr.File(label="Download scores")
        tmpl_btn.click(template_csv, None, tmpl)
        run.click(score_file, upload, [table, download])

    with gr.Tab("About"):
        gr.Markdown(
            "**Pipeline:** physics features (inter-stand draft ratios, mass-flow continuity, friction and "
            "torque collapse, looper tension) → KNN imputation, winsorising, quantile and robust scaling → "
            "top-50 SHAP features → PCA / KMeans / IsolationForest / LOF manifold features → five tree "
            "models → performance-weighted rank averaging.\n\n"
            "**Outputs:** `defect_score` ranks a coil against the out-of-fold predictions on the training "
            "coils; `defect_probability` calibrates that score with isotonic regression; `defect_flag` uses "
            "the threshold that maximises out-of-fold F1.\n\n"
            "Code: [github.com/kriti1730-30/alphadefect-steel-defect-detection]"
            "(https://github.com/kriti1730-30/alphadefect-steel-defect-detection) · "
            f"Model: [huggingface.co/{HUB_REPO_ID}](https://huggingface.co/{HUB_REPO_ID})"
        )

if __name__ == "__main__":
    demo.launch()
