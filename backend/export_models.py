"""Xuất lưu 3 mô hình (Linear, Logistic, Random Forest) và thống kê thật cho SmartLife AI."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent.parent
DATASET_PATH = PROJECT_ROOT / "archive" / "Smartphone Addiction.csv"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"

NUMERIC_COLS = [
    "age",
    "daily_screen_time_hours",
    "social_media_hours",
    "gaming_hours",
    "work_study_hours",
    "sleep_hours",
    "notifications_per_day",
    "app_opens_per_day",
    "weekend_screen_time",
    "phone_free_time_per_day",
    "failed_usage_reduction_attempts",
]
COUNT_INT_COLS = ["age", "notifications_per_day", "app_opens_per_day"]
CAT_IMPUTE_COLS = ["gender", "stress_level", "academic_work_impact"]

FREQ_MAP = {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4}
LABEL_MAPPINGS = {
    "academic_work_impact": {"No": 0, "Yes": 1},
    "stress_level": {"Low": 0, "Medium": 1, "High": 2},
    "nomophobia_level": {"Very Low": 0, "Low": 1, "Moderate": 2, "High": 3, "Very High": 4},
    "phone_usage_during_meals": FREQ_MAP,
    "phone_usage_during_conversations": FREQ_MAP,
    "phantom_notification_experience": {
        "Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Very Often": 4
    },
}


def main() -> None:
    print(f"1. Đọc dataset: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Thống kê tổng quan trên dữ liệu gốc
    target_counts = df["addicted_label"].value_counts().to_dict()
    impact_counts = df["academic_work_impact"].dropna().value_counts().to_dict()

    # Chia 80% train / 20% test trước khi fit thống kê để tránh Data Leakage
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["addicted_label"]
    )
    df_train = df_train.copy()
    df_test = df_test.copy()

    medians = df_train[NUMERIC_COLS].median()
    modes = {c: df_train[c].mode()[0] for c in CAT_IMPUTE_COLS}

    df_train[NUMERIC_COLS] = df_train[NUMERIC_COLS].fillna(medians)
    df_test[NUMERIC_COLS] = df_test[NUMERIC_COLS].fillna(medians)
    for c, m in modes.items():
        df_train[c] = df_train[c].fillna(m)
        df_test[c] = df_test[c].fillna(m)

    iqr_bounds = {}
    for col in NUMERIC_COLS:
        q1, q3 = float(df_train[col].quantile(0.25)), float(df_train[col].quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_bounds[col] = [lo, hi]
        df_train[col] = df_train[col].clip(lower=lo, upper=hi)
        df_test[col] = df_test[col].clip(lower=lo, upper=hi)

    for col in COUNT_INT_COLS:
        df_train[col] = df_train[col].round().astype("int64")
        df_test[col] = df_test[col].round().astype("int64")

    for col, mapping in LABEL_MAPPINGS.items():
        df_train[col] = df_train[col].map(mapping).astype("int64")
        df_test[col] = df_test[col].map(mapping).astype("int64")

    df_train = pd.get_dummies(df_train, columns=["gender"], drop_first=True, dtype="int64")
    df_test = pd.get_dummies(df_test, columns=["gender"], drop_first=True, dtype="int64")
    df_test = df_test[df_train.columns]

    # Lưu sample thô (chưa scale) cho hồ sơ mẫu / explorer
    raw_clean = df.dropna().head(500).copy()

    # Chuẩn hóa Z-score 11 biến định lượng
    scaler = StandardScaler()
    df_train[NUMERIC_COLS] = scaler.fit_transform(df_train[NUMERIC_COLS])
    df_test[NUMERIC_COLS] = scaler.transform(df_test[NUMERIC_COLS])

    # 1. Linear Regression: dự đoán daily_screen_time_hours theo weekend_screen_time
    print("2. Huấn luyện & lưu Linear Regression...")
    lin_model = LinearRegression()
    lin_model.fit(df_train[["weekend_screen_time"]], df_train["daily_screen_time_hours"])
    y_lin_pred = lin_model.predict(df_test[["weekend_screen_time"]])
    y_lin_true = df_test["daily_screen_time_hours"].values
    lin_metrics = {
        "target": "daily_screen_time_hours",
        "feature": "weekend_screen_time",
        "unit": "Z-score (giờ/ngày đã chuẩn hóa)",
        "mae": round(float(mean_absolute_error(y_lin_true, y_lin_pred)), 4),
        "mse": round(float(mean_squared_error(y_lin_true, y_lin_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_lin_true, y_lin_pred))), 4),
        "r2": round(float(r2_score(y_lin_true, y_lin_pred)), 4),
    }

    # Mẫu 250 điểm residual thật cho biểu đồ Residual Plot
    res_idx = np.linspace(0, len(y_lin_true) - 1, 250, dtype=int)
    residual_points = [
        {
            "actual": round(float(y_lin_true[i]), 4),
            "predicted": round(float(y_lin_pred[i]), 4),
            "residual": round(float(y_lin_true[i] - y_lin_pred[i]), 4),
        }
        for i in res_idx
    ]

    # 2. Logistic Regression: phân loại addicted_label
    print("3. Huấn luyện & lưu Logistic Regression...")
    X_train = df_train.drop(columns=["addicted_label"])
    y_train = df_train["addicted_label"]
    X_test = df_test.drop(columns=["addicted_label"])
    y_test = df_test["addicted_label"]

    log_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    log_model.fit(X_train, y_train)
    y_log_pred = log_model.predict(X_test)
    y_log_prob = log_model.predict_proba(X_test)[:, 1]
    log_metrics = {
        "target": "addicted_label",
        "accuracy": round(float(accuracy_score(y_test, y_log_pred)), 4),
        "precision": round(float(precision_score(y_test, y_log_pred)), 4),
        "recall": round(float(recall_score(y_test, y_log_pred)), 4),
        "f1": round(float(f1_score(y_test, y_log_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_log_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_log_pred).tolist(),
    }

    # 3. Random Forest (Tuned + Balanced): phân loại addicted_label
    print("4. Huấn luyện & lưu Random Forest (Tuned + Balanced)...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=5,
        max_features="sqrt",
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    rf_model.fit(X_train, y_train)
    y_rf_pred = rf_model.predict(X_test)
    y_rf_prob = rf_model.predict_proba(X_test)[:, 1]
    rf_metrics = {
        "target": "addicted_label",
        "accuracy": round(float(accuracy_score(y_test, y_rf_pred)), 4),
        "precision": round(float(precision_score(y_test, y_rf_pred)), 4),
        "recall": round(float(recall_score(y_test, y_rf_pred)), 4),
        "f1": round(float(f1_score(y_test, y_rf_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_rf_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_rf_pred).tolist(),
    }

    # 4. CalibratedClassifierCV: hiệu chỉnh xác suất nguy cơ addicted_label
    print("5. Huấn luyện & lưu CalibratedClassifierCV...")
    cal_model = CalibratedClassifierCV(
        estimator=LinearSVC(class_weight="balanced", random_state=42),
        method="sigmoid",
        cv=3,
    )
    cal_model.fit(X_train, y_train)
    y_cal_pred = cal_model.predict(X_test)
    y_cal_prob = cal_model.predict_proba(X_test)[:, 1]
    cal_metrics = {
        "target": "addicted_label",
        "accuracy": round(float(accuracy_score(y_test, y_cal_pred)), 4),
        "precision": round(float(precision_score(y_test, y_cal_pred)), 4),
        "recall": round(float(recall_score(y_test, y_cal_pred)), 4),
        "f1": round(float(f1_score(y_test, y_cal_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_cal_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_cal_pred).tolist(),
    }

    feature_cols = X_train.columns.tolist()
    feat_imp = [
        {"feature": col, "importance": round(float(val), 6)}
        for col, val in sorted(zip(feature_cols, rf_model.feature_importances_), key=lambda x: x[1], reverse=True)
    ]

    # 4. K-Means Clustering (tách riêng khỏi 3 model dự đoán để khám phá nhóm hành vi)
    print("5. Huấn luyện K-Means (k=3) phục vụ Behavior Explorer...")
    cluster_cols = ["daily_screen_time_hours", "sleep_hours", "social_media_hours", "weekend_screen_time"]
    km_sample = df_train[cluster_cols].sample(n=30000, random_state=42)
    kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans_model.fit(km_sample)

    # Lưu artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lin_model, ARTIFACTS_DIR / "linear_model.joblib")
    joblib.dump(log_model, ARTIFACTS_DIR / "logistic_model.joblib")
    joblib.dump(rf_model, ARTIFACTS_DIR / "rf_model.joblib", compress=3)
    joblib.dump(cal_model, ARTIFACTS_DIR / "calibrated_model.joblib")
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(feature_cols, ARTIFACTS_DIR / "feature_columns.joblib")
    joblib.dump(kmeans_model, ARTIFACTS_DIR / "kmeans_model.joblib")
    raw_clean.to_csv(ARTIFACTS_DIR / "sample_records.csv", index=False)

    # Thống kê phân bố thật để Dashboard tải tức thì
    screen_hist_counts, screen_hist_edges = np.histogram(df["daily_screen_time_hours"].dropna(), bins=15)
    screen_hist = [
        {
            "bin": f"{screen_hist_edges[i]:.1f}–{screen_hist_edges[i+1]:.1f}h",
            "count": int(screen_hist_counts[i]),
        }
        for i in range(len(screen_hist_counts))
    ]

    corr_cols = [
        "daily_screen_time_hours", "weekend_screen_time", "social_media_hours",
        "work_study_hours", "gaming_hours", "sleep_hours", "notifications_per_day",
        "app_opens_per_day", "addicted_label",
    ]
    corr_df = df_train[corr_cols].corr().round(3)
    corr_matrix = {
        "columns": corr_cols,
        "values": corr_df.values.tolist(),
    }

    # Mẫu 400 điểm thật cho Scatter Plot (Sleep vs Screen Time + Cluster)
    sc_sample = df.dropna(subset=["daily_screen_time_hours", "sleep_hours", "social_media_hours", "weekend_screen_time"]).sample(n=400, random_state=42)
    sc_scaled = scaler.transform(sc_sample[NUMERIC_COLS])
    sc_df_scaled = pd.DataFrame(sc_scaled, columns=NUMERIC_COLS)
    clusters = kmeans_model.predict(sc_df_scaled[cluster_cols])

    scatter_points = [
        {
            "daily_screen_time_hours": round(float(r["daily_screen_time_hours"]), 2),
            "sleep_hours": round(float(r["sleep_hours"]), 2),
            "social_media_hours": round(float(r["social_media_hours"]), 2),
            "addicted_label": int(r["addicted_label"]),
            "academic_work_impact": str(r["academic_work_impact"]),
            "stress_level": str(r["stress_level"]),
            "cluster": int(c),
        }
        for (_, r), c in zip(sc_sample.iterrows(), clusters)
    ]

    metadata = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "total_rows": int(len(df)),
            "total_cols": int(df.shape[1] + 1),  # gồm cả id ban đầu
            "avg_screen_time": round(float(df["daily_screen_time_hours"].mean()), 2),
            "avg_weekend_screen_time": round(float(df["weekend_screen_time"].mean()), 2),
            "avg_sleep_hours": round(float(df["sleep_hours"].mean()), 2),
            "avg_social_media_hours": round(float(df["social_media_hours"].mean()), 2),
            "addicted_distribution": {
                "0": int(target_counts.get(0, 0)),
                "1": int(target_counts.get(1, 0)),
            },
            "academic_impact_distribution": {str(k): int(v) for k, v in impact_counts.items()},
            "has_time_series": False,
        },
        "scaler_stats": {
            "mean": {c: round(float(m), 6) for c, m in zip(NUMERIC_COLS, scaler.mean_)},
            "scale": {c: round(float(s), 6) for c, s in zip(NUMERIC_COLS, scaler.scale_)},
        },
        "iqr_bounds": iqr_bounds,
        "feature_columns": feature_cols,
        "evaluation": {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "linear_regression": lin_metrics,
            "logistic_regression": log_metrics,
            "random_forest": rf_metrics,
            "calibrated_classifier": cal_metrics,
            "residual_points": residual_points,
        },
        "feature_importances": feat_imp,
        "screen_histogram": screen_hist,
        "correlation_matrix": corr_matrix,
        "scatter_points": scatter_points,
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"6. Hoàn tất! Đã lưu toàn bộ artifacts tại: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
