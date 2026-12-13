"""Tái sử dụng chính xác pipeline tiền xử lý cho 1 bản ghi đầu vào."""
from typing import Any, Dict, List

import pandas as pd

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


def transform_input_record(
    raw_dict: Dict[str, Any],
    feature_columns: List[str],
    scaler: Any,
    iqr_bounds: Dict[str, list] | None = None,
) -> pd.DataFrame:
    """Mã hóa và chuẩn hóa Z-score một bản ghi theo đúng thứ tự feature lúc huấn luyện."""
    row = dict(raw_dict)
    gender = row.pop("gender")
    row["gender_Male"] = 1 if gender == "Male" else 0
    row["gender_Other"] = 1 if gender == "Other" else 0

    for col, mapping in LABEL_MAPPINGS.items():
        val = row[col]
        row[col] = mapping[val] if isinstance(val, str) else int(val)

    if iqr_bounds:
        for col, bounds in iqr_bounds.items():
            if col in row:
                row[col] = max(bounds[0], min(bounds[1], float(row[col])))

    df_in = pd.DataFrame([row])[feature_columns].copy()
    df_in[NUMERIC_COLS] = scaler.transform(df_in[NUMERIC_COLS])
    return df_in
