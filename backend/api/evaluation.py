"""Router thông tin mô hình, đánh giá và feature importance (/api/models/*)."""
from fastapi import APIRouter

from models.model_loader import registry

router = APIRouter(prefix="/api/models", tags=["Models"])


@router.get("")
def list_models():
    if not registry.loaded:
        return {"status": "model_not_connected", "missing_files": registry.missing_files, "models": []}
    return {
        "status": "connected",
        "exported_at": registry.metadata.get("exported_at"),
        "models": [
            {
                "name": "Logistic Regression",
                "task": "Classification",
                "target": "addicted_label",
                "metrics": registry.metadata["evaluation"]["logistic_regression"],
            },
            {
                "name": "Random Forest",
                "task": "Classification",
                "target": "addicted_label",
                "metrics": registry.metadata["evaluation"]["random_forest"],
            },
            {
                "name": "Linear Regression",
                "task": "Regression",
                "target": "daily_screen_time_hours",
                "metrics": registry.metadata["evaluation"]["linear_regression"],
            },
        ],
    }


@router.get("/evaluation")
def model_evaluation():
    if not registry.loaded:
        return {"status": "model_not_connected", "missing_files": registry.missing_files}
    return {"status": "connected", "evaluation": registry.metadata["evaluation"]}


@router.get("/feature-importance")
def model_feature_importance():
    if not registry.loaded:
        return {"status": "model_not_connected", "missing_files": registry.missing_files, "features": []}
    return {
        "status": "connected",
        "model": "Random Forest",
        "features": registry.metadata["feature_importances"],
    }
