"""Score coils from a CSV with columns X1..X49 (CoilID optional).

    python scripts/predict.py --input coils.csv --output scores.csv

Uses models/ when present, otherwise downloads the model from the Hugging Face Hub.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alphadefect import AlphaDefectModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--model-dir", default=str(ROOT / "models"))
args = ap.parse_args()

model_dir = Path(args.model_dir)
model = (AlphaDefectModel.load(model_dir) if (model_dir / "alphadefect_model.joblib").exists()
         else AlphaDefectModel.from_hub())
scores = model.predict(pd.read_csv(args.input))
scores.to_csv(args.output, index=False)
print(f"scored {len(scores):,} coils, {int(scores['defect_flag'].sum())} flagged -> {args.output}")
