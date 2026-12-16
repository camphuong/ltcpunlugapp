"""Router các API mới theo chuẩn Smart Detox AI: /api/features, /api/random-profile, /api/challenge/*."""
import random
from typing import Any, Dict, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from models.model_loader import registry
from schemas.prediction_schema import BehaviorInput
from services.challenge_db import clear_challenges_db
from services.challenge_service import (
    add_custom_task,
    complete_challenge_task,
    edit_task_title,
    generate_personalized_challenge,
    get_challenge_progress,
    remove_task,
    run_final_assessment,
)
from services.dataset_service import FEATURE_SCHEMA
from services.personality_service import classify_personality

router = APIRouter(prefix="/api", tags=["Detox Challenge & Features"])


class ChallengeGenerateRequest(BaseModel):
    profile: BehaviorInput
    duration_days: int = Field(7, ge=7, le=30)
    goal: str = "Cân bằng thời gian sử dụng điện thoại"


class TaskCompleteRequest(BaseModel):
    task_id: int
    completed: bool
    note: Optional[str] = ""


class TaskAddRequest(BaseModel):
    challenge_id: int
    day_number: int = Field(..., ge=1, le=30)
    task_title: str = Field(..., min_length=1, max_length=250)


class TaskUpdateTitleRequest(BaseModel):
    task_id: int
    task_title: str = Field(..., min_length=1, max_length=250)


@router.get("/features")
def get_features_schema():
    return {
        "raw_features": FEATURE_SCHEMA,
        "model_feature_order": registry.feature_columns,
        "models_connected": registry.loaded,
    }


@router.post("/random-profile")
def generate_random_profile():
    """Lấy mẫu ngẫu nhiên từ phân bố dữ liệu thật (chỉ là hồ sơ giả lập)."""
    if registry.sample_df is None or registry.sample_df.empty:
        raise HTTPException(status_code=503, detail="Chưa tải được tập mẫu dữ liệu thực tế.")
    row = registry.sample_df.sample(n=1, random_state=random.randint(1, 100000)).iloc[0].to_dict()
    row.pop("addicted_label", None)
    row["age"] = int(row["age"])
    row["notifications_per_day"] = int(row["notifications_per_day"])
    row["app_opens_per_day"] = int(row["app_opens_per_day"])
    row["phone_free_time_per_day"] = int(row["phone_free_time_per_day"])
    row["failed_usage_reduction_attempts"] = int(row["failed_usage_reduction_attempts"])
    return {
        "is_simulated_profile": True,
        "note": "Hồ sơ ngẫu nhiên được lấy mẫu từ phân bố dữ liệu thực tế, không đại diện cho người thật.",
        "profile": row,
    }


@router.post("/challenge/generate")
def api_generate_challenge(
    req: ChallengeGenerateRequest,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    try:
        return generate_personalized_challenge(
            profile=req.profile.model_dump(),
            duration_days=req.duration_days,
            goal=req.goal,
            client_id=x_client_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/challenge/complete")
def api_complete_task(
    req: TaskCompleteRequest,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    try:
        return complete_challenge_task(req.task_id, req.completed, req.note or "", client_id=x_client_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/challenge/task/add")
def api_add_task(
    req: TaskAddRequest,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    try:
        return add_custom_task(req.challenge_id, req.day_number, req.task_title, client_id=x_client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/challenge/task/update")
def api_update_task_title(
    req: TaskUpdateTitleRequest,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    try:
        return edit_task_title(req.task_id, req.task_title, client_id=x_client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/challenge/task/{task_id}")
def api_delete_task(
    task_id: int,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    return remove_task(task_id, client_id=x_client_id)


@router.get("/challenge/progress")
def api_challenge_progress(x_client_id: Optional[str] = Header(default=None, alias="X-Client-Id")):
    if not x_client_id:
        return {"has_active": False, "garden": {"completed_challenges_count": 0, "sprouts": []}}
    return get_challenge_progress(client_id=x_client_id)


@router.post("/challenge/final-assessment")
def api_final_assessment(
    profile: BehaviorInput,
    x_client_id: str = Header(default="default", alias="X-Client-Id"),
):
    try:
        return run_final_assessment(profile.model_dump(), client_id=x_client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/challenge/reset")
def api_reset_challenges(x_client_id: str = Header(default="default", alias="X-Client-Id")):
    clear_challenges_db(client_id=x_client_id)
    return {"status": "cleared"}


@router.post("/personality/analyze")
def api_analyze_personality(profile: Optional[Dict[str, Any]] = None):
    return classify_personality(profile)
