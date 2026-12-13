"""Dịch vụ mô phỏng What-If chạy cả 3 mô hình thật cho hồ sơ hiện tại và kịch bản thay đổi."""
from typing import Any, Dict

from services.prediction_service import run_all_predictions


def simulate_behavior(current_input: Dict[str, Any], simulated_input: Dict[str, Any]) -> Dict[str, Any]:
    current_res = run_all_predictions(current_input)
    if current_res["status"] != "connected":
        return {
            "status": current_res["status"],
            "message": current_res["message"],
            "missing_files": current_res.get("missing_files", []),
        }

    simulated_res = run_all_predictions(simulated_input)

    cur_models = {m["model_name"]: m for m in current_res["models"]}
    sim_models = {m["model_name"]: m for m in simulated_res["models"]}

    log_cur_p = cur_models["Logistic Regression"]["probability"]["class_1"]
    log_sim_p = sim_models["Logistic Regression"]["probability"]["class_1"]
    rf_cur_p = cur_models["Random Forest"]["probability"]["class_1"]
    rf_sim_p = sim_models["Random Forest"]["probability"]["class_1"]
    lin_cur_h = cur_models["Linear Regression"]["prediction_hours"]
    lin_sim_h = sim_models["Linear Regression"]["prediction_hours"]

    agree = cur_models["Logistic Regression"]["prediction"] == cur_models["Random Forest"]["prediction"]
    sim_agree = sim_models["Logistic Regression"]["prediction"] == sim_models["Random Forest"]["prediction"]

    return {
        "status": "connected",
        "current_profile": current_input,
        "simulated_profile": simulated_input,
        "current_predictions": current_res["models"],
        "simulated_predictions": simulated_res["models"],
        "comparison": {
            "logistic_prob_change": round((log_sim_p - log_cur_p) * 100, 2),
            "rf_prob_change": round((rf_sim_p - rf_cur_p) * 100, 2),
            "linear_hours_change": round(lin_sim_h - lin_cur_h, 2),
            "current_model_agreement": agree,
            "simulated_model_agreement": sim_agree,
        },
        "disclaimer": (
            "Đây là kết quả mô phỏng dựa trên mô hình dự đoán, "
            "không phải bằng chứng nhân quả hoặc chẩn đoán y khoa."
        ),
    }
