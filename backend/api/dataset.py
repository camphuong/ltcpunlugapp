"""Router dữ liệu (/api/dataset/*)."""
from typing import Optional
from fastapi import APIRouter, Query

from models.model_loader import registry
from services.dataset_service import FEATURE_SCHEMA, get_dataset_summary, get_sample_records

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


@router.get("/summary")
def dataset_summary():
    return get_dataset_summary()


@router.get("/features")
def dataset_features():
    return {
        "raw_features": FEATURE_SCHEMA,
        "model_feature_order": registry.feature_columns,
    }


@router.get("/sample")
def dataset_sample(
    limit: int = Query(30, ge=1, le=200),
    stress_level: Optional[str] = None,
    addicted_label: Optional[int] = None,
    gender: Optional[str] = None,
):
    return get_sample_records(
        limit=limit,
        stress_level=stress_level,
        addicted_label=addicted_label,
        gender=gender,
    )
