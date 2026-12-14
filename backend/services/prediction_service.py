"""Dịch vụ dự đoán thực tế bằng 3 mô hình đã lưu (Linear, Logistic, Random Forest)."""
from typing import Any, Dict

from models.model_loader import registry
from utils.preprocessing import transform_input_record


def run_all_predictions(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy đồng thời 3 mô hình thật và trả về đúng biến mục tiêu của từng mô hình."""
    if not registry.loaded:
        return {
            "status": "model_not_connected",
            "message": "Chưa kết nối được các file mô hình đã huấn luyện.",
            "missing_files": registry.missing_files,
            "models": [],
        }

    iqr_bounds = registry.metadata.get("iqr_bounds")
    df_scaled = transform_input_record(
        raw_input,
        feature_columns=registry.feature_columns,
        scaler=registry.scaler,
        iqr_bounds=iqr_bounds,
    )

    # 1. Logistic Regression -> dự đoán addicted_label (0 / 1)
    log_pred = int(registry.logistic_model.predict(df_scaled)[0])
    log_proba = (
        registry.logistic_model.predict_proba(df_scaled)[0].tolist()
        if hasattr(registry.logistic_model, "predict_proba")
        else None
    )

    # 2. Random Forest -> dự đoán addicted_label (0 / 1)
    rf_pred = int(registry.rf_model.predict(df_scaled)[0])
    rf_proba = (
        registry.rf_model.predict_proba(df_scaled)[0].tolist()
        if hasattr(registry.rf_model, "predict_proba")
        else None
    )

    # 3. CalibratedClassifierCV -> dự đoán addicted_label + xác suất hiệu chỉnh
    cal_pred = int(registry.calibrated_model.predict(df_scaled)[0])
    cal_proba = (
        registry.calibrated_model.predict_proba(df_scaled)[0].tolist()
        if hasattr(registry.calibrated_model, "predict_proba")
        else None
    )

    # Phân cụm K-Means (tách riêng với 3 mô hình dự đoán)
    cluster_id = None
    if registry.kmeans_model is not None:
        cluster_cols = ["daily_screen_time_hours", "sleep_hours", "social_media_hours", "weekend_screen_time"]
        cluster_id = int(registry.kmeans_model.predict(df_scaled[cluster_cols])[0])

    return {
        "status": "connected",
        "cluster_group": cluster_id,
        "models": [
            {
                "model_name": "Logistic Regression",
                "task_type": "classification",
                "target_variable": "addicted_label",
                "prediction": log_pred,
                "prediction_label": "Nguy cơ nghiện (1)" if log_pred == 1 else "Không nghiện (0)",
                "probability": {
                    "class_0": round(log_proba[0], 4),
                    "class_1": round(log_proba[1], 4),
                } if log_proba else None,
                "status": "ok",
                "model_info": registry.metadata["evaluation"]["logistic_regression"],
            },
            {
                "model_name": "Random Forest",
                "task_type": "classification",
                "target_variable": "addicted_label",
                "prediction": rf_pred,
                "prediction_label": "Nguy cơ nghiện (1)" if rf_pred == 1 else "Không nghiện (0)",
                "probability": {
                    "class_0": round(rf_proba[0], 4),
                    "class_1": round(rf_proba[1], 4),
                } if rf_proba else None,
                "status": "ok",
                "model_info": registry.metadata["evaluation"]["random_forest"],
            },
            {
                "model_name": "CalibratedClassifierCV",
                "task_type": "classification",
                "target_variable": "addicted_label",
                "prediction": cal_pred,
                "prediction_label": "Nguy cơ nghiện (1)" if cal_pred == 1 else "Không nghiện (0)",
                "probability": {
                    "class_0": round(cal_proba[0], 4),
                    "class_1": round(cal_proba[1], 4),
                } if cal_proba else None,
                "status": "ok",
                "model_info": registry.metadata["evaluation"].get("calibrated_classifier", {}),
            },
        ],
    }
