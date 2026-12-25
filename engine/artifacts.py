import hashlib
import json
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from engine.data import DATA_PATH, PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILE = "xgboost.json"
SCORES_FILE = "scores.csv"
METRICS_FILE = "metrics.json"


class ArtifactError(RuntimeError):
    """The saved model is missing or doesn't match the dataset."""


def data_fingerprint(path=DATA_PATH) -> str:
    """Hash of the dataset, ignoring line endings (git may convert them)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save_artifacts(model, scores: pd.DataFrame, metrics: dict, model_dir=MODEL_DIR) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(model_dir / MODEL_FILE)
    scores.to_csv(model_dir / SCORES_FILE, index=False, float_format="%.6f")
    (model_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def load_artifacts(df: pd.DataFrame, model_dir=MODEL_DIR) -> dict:
    """Loads the saved model, its metrics, and per-customer scores in df's row order."""
    model_dir = Path(model_dir)
    if not all((model_dir / f).exists() for f in (MODEL_FILE, SCORES_FILE, METRICS_FILE)):
        raise ArtifactError("No saved model found.")

    metrics = json.loads((model_dir / METRICS_FILE).read_text(encoding="utf-8"))
    if metrics["data_sha256"] != data_fingerprint():
        raise ArtifactError("The dataset has changed since the model was trained.")

    model = XGBClassifier()
    model.load_model(model_dir / MODEL_FILE)
    scores = pd.read_csv(model_dir / SCORES_FILE).set_index("customerID").loc[df["customerID"]].reset_index()
    return {"model": model, "scores": scores, "metrics": metrics}
