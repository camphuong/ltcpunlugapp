"""Tải các file model đã huấn luyện sẵn từ đĩa (không tự ý huấn luyện lại)."""
import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

REQUIRED_FILES = [
    "calibrated_model.joblib",
    "logistic_model.joblib",
    "rf_model.joblib",
    "scaler.joblib",
    "feature_columns.joblib",
    "model_metadata.json",
]


class ModelRegistry:
    """Quản lý nạp và giữ cache các mô hình ML đã lưu."""

    def __init__(self) -> None:
        self.loaded: bool = False
        self.missing_files: list[str] = []
        self.linear_model: Any = None
        self.weekend_linear_model: Any = None
        self.svm_model: Any = None
        self.calibrated_model: Any = None
        self.logistic_model: Any = None
        self.rf_model: Any = None
        self.scaler: Any = None
        self.kmeans_model: Any = None
        self.feature_columns: list[str] = []
        self.metadata: Dict[str, Any] = {}
        self.sample_df: Optional[pd.DataFrame] = None
        self.load()

    def load(self) -> None:
        missing = [f for f in REQUIRED_FILES if not (ARTIFACTS_DIR / f).exists()]
        if missing:
            self.loaded = False
            self.missing_files = missing
            return

        lin_path = ARTIFACTS_DIR / "linear_model.joblib"
        if lin_path.exists():
            self.linear_model = joblib.load(lin_path)
        wlin_path = ARTIFACTS_DIR / "weekend_linear_model.joblib"
        if wlin_path.exists():
            self.weekend_linear_model = joblib.load(wlin_path)
        svm_path = ARTIFACTS_DIR / "svm_model.joblib"
        if svm_path.exists():
            self.svm_model = joblib.load(svm_path)
        self.calibrated_model = joblib.load(ARTIFACTS_DIR / "calibrated_model.joblib")
        self.logistic_model = joblib.load(ARTIFACTS_DIR / "logistic_model.joblib")
        self.rf_model = joblib.load(ARTIFACTS_DIR / "rf_model.joblib")
        self.scaler = joblib.load(ARTIFACTS_DIR / "scaler.joblib")
        self.feature_columns = joblib.load(ARTIFACTS_DIR / "feature_columns.joblib")
        with open(ARTIFACTS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        km_path = ARTIFACTS_DIR / "kmeans_model.joblib"
        if km_path.exists():
            self.kmeans_model = joblib.load(km_path)

        sample_path = ARTIFACTS_DIR / "sample_records.csv"
        if sample_path.exists():
            self.sample_df = pd.read_csv(sample_path)

        self.loaded = True
        self.missing_files = []


registry = ModelRegistry()
