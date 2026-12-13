"""Schema dữ liệu đầu vào/đầu ra cho API dự đoán và mô phỏng SmartLife AI."""
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field


class BehaviorInput(BaseModel):
    age: int = Field(..., ge=18, le=35)
    gender: Literal["Female", "Male", "Other"]
    daily_screen_time_hours: float = Field(..., ge=0.5, le=15.0)
    weekend_screen_time: float = Field(..., ge=0.5, le=17.56)
    social_media_hours: float = Field(..., ge=0.0, le=8.0)
    gaming_hours: float = Field(..., ge=0.0, le=4.0)
    work_study_hours: float = Field(..., ge=0.0, le=6.0)
    sleep_hours: float = Field(..., ge=4.5, le=9.0)
    notifications_per_day: int = Field(150, ge=20, le=250)
    app_opens_per_day: int = Field(104, ge=15, le=180)
    phone_free_time_per_day: int = Field(..., ge=0, le=10)
    stress_level: Literal["Low", "Medium", "High"]
    academic_work_impact: Literal["No", "Yes"]
    nomophobia_level: Literal["Very Low", "Low", "Moderate", "High", "Very High"] = "Moderate"
    failed_usage_reduction_attempts: int = Field(3, ge=0, le=10)
    phone_usage_during_meals: Literal["Never", "Rarely", "Sometimes", "Often", "Always"]
    phone_usage_during_conversations: Literal["Never", "Rarely", "Sometimes", "Often", "Always"]
    phantom_notification_experience: Literal["Never", "Rarely", "Sometimes", "Often", "Very Often"]


class SimulationRequest(BaseModel):
    current: BehaviorInput
    simulated: BehaviorInput


class DetoxChallengeLog(BaseModel):
    date: str
    goal: str
    completed: bool
    screen_time_hours: Optional[float] = None
