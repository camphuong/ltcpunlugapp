"""Router dự đoán AI (/api/predict)."""
from fastapi import APIRouter, HTTPException

from schemas.prediction_schema import BehaviorInput
from services.prediction_service import run_all_predictions

router = APIRouter(prefix="/api", tags=["Prediction"])


@router.post("/predict")
def predict_endpoint(payload: BehaviorInput):
    try:
        return run_all_predictions(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi dự đoán: {exc}") from exc
