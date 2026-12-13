"""Dịch vụ cung cấp thống kê dataset thật, schema features và bản ghi mẫu."""
from typing import Any, Dict, Optional

from models.model_loader import registry

FEATURE_SCHEMA = [
    {"name": "age", "label": "Độ tuổi", "type": "numeric", "min": 18, "max": 35, "step": 1, "unit": "tuổi"},
    {"name": "gender", "label": "Giới tính", "type": "categorical", "options": ["Female", "Male", "Other"]},
    {"name": "daily_screen_time_hours", "label": "Thời gian dùng màn hình/ngày", "type": "numeric", "min": 0.5, "max": 15.0, "step": 0.1, "unit": "giờ"},
    {"name": "weekend_screen_time", "label": "Thời gian dùng cuối tuần", "type": "numeric", "min": 0.5, "max": 17.5, "step": 0.1, "unit": "giờ"},
    {"name": "social_media_hours", "label": "Thời gian mạng xã hội", "type": "numeric", "min": 0.0, "max": 8.0, "step": 0.1, "unit": "giờ"},
    {"name": "gaming_hours", "label": "Thời gian chơi game", "type": "numeric", "min": 0.0, "max": 4.0, "step": 0.1, "unit": "giờ"},
    {"name": "work_study_hours", "label": "Học tập / làm việc trên ĐT", "type": "numeric", "min": 0.0, "max": 6.0, "step": 0.1, "unit": "giờ"},
    {"name": "sleep_hours", "label": "Thời gian ngủ", "type": "numeric", "min": 4.5, "max": 9.0, "step": 0.1, "unit": "giờ"},
    {"name": "phone_free_time_per_day", "label": "Thời gian không dùng ĐT", "type": "numeric", "min": 0, "max": 10, "step": 1, "unit": "giờ"},
    {"name": "stress_level", "label": "Mức độ căng thẳng", "type": "categorical", "options": ["Low", "Medium", "High"]},
    {"name": "academic_work_impact", "label": "Ảnh hưởng học tập / công việc", "type": "categorical", "options": ["No", "Yes"]},
    {"name": "phone_usage_during_meals", "label": "Dùng ĐT trong bữa ăn", "type": "categorical", "options": ["Never", "Rarely", "Sometimes", "Often", "Always"]},
    {"name": "phone_usage_during_conversations", "label": "Dùng ĐT khi trò chuyện", "type": "categorical", "options": ["Never", "Rarely", "Sometimes", "Often", "Always"]},
    {"name": "phantom_notification_experience", "label": "Cảm giác thông báo ảo", "type": "categorical", "options": ["Never", "Rarely", "Sometimes", "Often", "Very Often"]},
]


def get_dataset_summary() -> Dict[str, Any]:
    if not registry.loaded:
        return {"status": "model_not_connected", "missing_files": registry.missing_files}
    return {
        "status": "connected",
        "summary": registry.metadata["dataset"],
        "screen_histogram": registry.metadata["screen_histogram"],
        "correlation_matrix": registry.metadata["correlation_matrix"],
        "scatter_points": registry.metadata["scatter_points"],
    }


def get_sample_records(
    limit: int = 30,
    stress_level: Optional[str] = None,
    addicted_label: Optional[int] = None,
    gender: Optional[str] = None,
) -> Dict[str, Any]:
    if registry.sample_df is None:
        return {"records": [], "total": 0}
    df = registry.sample_df.copy()
    if stress_level and stress_level != "All":
        df = df[df["stress_level"] == stress_level]
    if addicted_label is not None:
        df = df[df["addicted_label"] == addicted_label]
    if gender and gender != "All":
        df = df[df["gender"] == gender]

    total = int(len(df))
    records = df.head(limit).to_dict(orient="records")
    return {"records": records, "total": total}
