"""Rule-based + KNN Phone Addiction Personality classifier dựa trên dữ liệu thật của dataset."""
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from models.model_loader import registry

PERSONALITY_CATALOG: Dict[str, Dict[str, Any]] = {
    "night_owl": {
        "id": "night_owl",
        "code": "NIGHT OWL",
        "name_vi": "Cú đêm kỹ thuật số",
        "short_desc": "Thường dùng điện thoại nhiều vào buổi tối và có xu hướng ngủ ít hơn mức khuyến nghị.",
        "color": "#7C4DFF",
        "hashtags": ["#CúĐêmKỹThuậtSố", "#BảoVệGiấcNgủ"],
        "characteristics": [
            "Thời gian sử dụng điện thoại hằng ngày và cuối tuần ở mức cao.",
            "Thời lượng giấc ngủ có xu hướng thấp hơn ngưỡng 7 giờ/ngày.",
            "Dễ bị cuốn vào màn hình vào khung giờ muộn trước khi ngủ.",
        ],
        "advice": [
            "Hạn chế sử dụng điện thoại ít nhất 30–45 phút trước giờ đi ngủ.",
            "Thiết lập giờ nghỉ kỹ thuật số cố định (VD: sau 22h30 bật chế độ Ngủ).",
            "Tạo thói quen thư giãn nhẹ nhàng trước khi ngủ như đọc sách giấy hoặc nghe nhạc không nhìn màn hình.",
        ],
        "recommended_goal": "Thử thách Cú đêm: Không sử dụng điện thoại trước khi ngủ",
        "recommended_duration_days": 7,
    },
    "notification_hunter": {
        "id": "notification_hunter",
        "code": "HUNTER",
        "name_vi": "Thợ săn thông báo",
        "short_desc": "Nhạy cảm với thông báo, thường kiểm tra điện thoại xen ngang bữa ăn hoặc khi trò chuyện.",
        "color": "#F59E0B",
        "hashtags": ["#ThợSănThôngBáo", "#TậpTrungSâu"],
        "characteristics": [
            "Thường xuyên có cảm giác thông báo ảo (Phantom Notification).",
            "Có thói quen kiểm tra điện thoại trong bữa ăn hoặc khi đang trò chuyện trực tiếp.",
            "Tần suất tương tác với mạng xã hội và điện thoại diễn ra liên tục.",
        ],
        "advice": [
            "Tắt thông báo đẩy của các ứng dụng giải trí, mạng xã hội không khẩn cấp.",
            "Hoàn thành trọn vẹn một đầu việc ngắn trước khi mở điện thoại kiểm tra.",
            "Thiết lập các khung giờ không chạm điện thoại (đặc biệt trong bữa ăn và khi gặp gỡ bạn bè).",
        ],
        "recommended_goal": "Thử thách Thợ săn thông báo: Hạn chế kiểm tra điện thoại liên tục",
        "recommended_duration_days": 7,
    },
    "procrastinator": {
        "id": "procrastinator",
        "code": "FOCUS?",
        "name_vi": "Kẻ trì hoãn",
        "short_desc": "Thời gian màn hình cao kèm dấu hiệu xao nhãng học tập/công việc và căng thẳng.",
        "color": "#38BDF8",
        "hashtags": ["#KẻTrìHoãn", "#Pomodoro25Phút"],
        "characteristics": [
            "Tổng thời gian dùng điện thoại mỗi ngày cao.",
            "Ghi nhận dấu hiệu ảnh hưởng đến học tập hoặc công việc.",
            "Dễ dùng điện thoại hoặc chơi game để né tránh áp lực/căng thẳng (lưu ý: không kết luận điện thoại là nguyên nhân duy nhất gây giảm kết quả học tập).",
        ],
        "advice": [
            "Áp dụng phương pháp Pomodoro (25 phút tập trung – 5 phút nghỉ).",
            "Đặt điện thoại ra khỏi tầm mắt hoặc sang phòng khác khi ngồi vào bàn học/làm việc.",
            "Chia nhỏ nhiệm vụ học tập thành từng bước 15–20 phút dễ bắt đầu.",
        ],
        "recommended_goal": "Thử thách Kẻ trì hoãn: Học tập tập trung không xao nhãng",
        "recommended_duration_days": 7,
    },
    "social_scroller": {
        "id": "social_scroller",
        "code": "SCROLLER",
        "name_vi": "Người lướt mạng xã hội",
        "short_desc": "Dành phần lớn thời gian cho mạng xã hội và ít thời gian cho hoạt động ngoài màn hình.",
        "color": "#EC4899",
        "hashtags": ["#LướtMXH", "#SốngThựcTế"],
        "characteristics": [
            "Thời lượng dành cho mạng xã hội chiếm tỷ trọng lớn trong ngày.",
            "Tổng thời gian sử dụng màn hình cao.",
            "Thời gian không dùng điện thoại (phone-free time) mỗi ngày còn hạn chế.",
        ],
        "advice": [
            "Đặt giới hạn thời gian sử dụng cho từng ứng dụng mạng xã hội.",
            "Thay thế 30–60 phút lướt mạng bằng hoạt động ngoài màn hình (đi bộ, thể thao, đọc sách).",
            "Tạo khoảng thời gian cố định hoàn toàn không vào mạng xã hội trong ngày.",
        ],
        "recommended_goal": "Thử thách Người lướt MXH: Giảm thời gian mạng xã hội",
        "recommended_duration_days": 7,
    },
    "balanced_user": {
        "id": "balanced_user",
        "code": "BALANCED",
        "name_vi": "Người dùng cân bằng",
        "short_desc": "Thời gian sử dụng điện thoại hợp lý, ngủ nghỉ ổn định và cân bằng tốt giữa online – offline.",
        "color": "#22C55E",
        "hashtags": ["#CânBằngSố", "#ThóiQuenLànhMạnh"],
        "characteristics": [
            "Thời gian sử dụng điện thoại hằng ngày ở mức hợp lý.",
            "Thời lượng giấc ngủ ổn định (khoảng 7 giờ trở lên).",
            "Duy trì tốt khoảng thời gian không dùng điện thoại và ít bị ảnh hưởng học tập/công việc.",
        ],
        "advice": [
            "Tiếp tục duy trì thói quen sinh hoạt và lịch ngủ nghỉ hiện tại.",
            "Tránh cầm điện thoại theo thói quen vô thức khi rảnh rỗi.",
            "Tham gia thử thách nhẹ để củng cố sự tập trung và sức khỏe số lâu dài.",
        ],
        "recommended_goal": "Thử thách Người dùng cân bằng: Duy trì thói quen lành mạnh",
        "recommended_duration_days": 7,
    },
}


def _compute_rule_scores(profile: Dict[str, Any]) -> tuple[str, float, Dict[str, float]]:
    screen = float(profile["daily_screen_time_hours"])
    weekend = float(profile.get("weekend_screen_time", screen))
    sleep = float(profile["sleep_hours"])
    social = float(profile["social_media_hours"])
    gaming = float(profile.get("gaming_hours", 0.0))
    phone_free = float(profile.get("phone_free_time_per_day", 2))
    stress = str(profile.get("stress_level", "Medium"))
    impact = str(profile.get("academic_work_impact", "No"))
    meals = str(profile.get("phone_usage_during_meals", "Sometimes"))
    conv = str(profile.get("phone_usage_during_conversations", "Sometimes"))
    phantom = str(profile.get("phantom_notification_experience", "Sometimes"))

    scores: Dict[str, float] = {
        "night_owl": 0.0,
        "notification_hunter": 0.0,
        "procrastinator": 0.0,
        "social_scroller": 0.0,
        "balanced_user": 0.0,
    }
    if sleep < 6.5:
        scores["night_owl"] += 45
    elif sleep < 7.0:
        scores["night_owl"] += 25
    if screen >= 8.0:
        scores["night_owl"] += 25
    elif screen >= 6.5:
        scores["night_owl"] += 15
    if weekend >= 9.5:
        scores["night_owl"] += 20

    if phantom in ("Often", "Very Often"):
        scores["notification_hunter"] += 40
    elif phantom == "Sometimes":
        scores["notification_hunter"] += 18
    if meals in ("Often", "Always"):
        scores["notification_hunter"] += 25
    if conv in ("Often", "Always"):
        scores["notification_hunter"] += 25
    if social >= 2.5:
        scores["notification_hunter"] += 10

    if impact == "Yes":
        scores["procrastinator"] += 40
    if screen >= 7.5:
        scores["procrastinator"] += 25
    if gaming >= 1.5:
        scores["procrastinator"] += 20
    if stress == "High":
        scores["procrastinator"] += 15

    if social >= 3.5:
        scores["social_scroller"] += 45
    elif social >= 2.5:
        scores["social_scroller"] += 25
    if screen >= 7.0:
        scores["social_scroller"] += 25
    if phone_free <= 2:
        scores["social_scroller"] += 25

    if screen <= 6.0:
        scores["balanced_user"] += 35
    elif screen <= 7.0:
        scores["balanced_user"] += 18
    if sleep >= 7.0:
        scores["balanced_user"] += 25
    if impact == "No":
        scores["balanced_user"] += 20
    if phone_free >= 3:
        scores["balanced_user"] += 20

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[0][0], ranked[0][1], scores


_KNN_CACHE: Dict[str, Any] = {}


def _ensure_knn_models() -> Optional[Dict[str, Any]]:
    if _KNN_CACHE.get("ready"):
        return _KNN_CACHE
    df = registry.sample_df
    if df is None or df.empty:
        return None
    knn_cols = ["daily_screen_time_hours", "sleep_hours", "social_media_hours", "weekend_screen_time"]
    sub = df.dropna(subset=knn_cols).copy()
    if len(sub) < 20:
        return None

    labels = [_compute_rule_scores(row)[0] for row in sub.to_dict(orient="records")]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sub[knn_cols].values)

    knn_clf = KNeighborsClassifier(n_neighbors=7)
    knn_clf.fit(X_scaled, labels)

    non_addicted_df = sub[sub["addicted_label"] == 0]
    nn_non_addicted = None
    if len(non_addicted_df) >= 7:
        X_non_scaled = scaler.transform(non_addicted_df[knn_cols].values)
        nn_non_addicted = NearestNeighbors(n_neighbors=7)
        nn_non_addicted.fit(X_non_scaled)

    _KNN_CACHE.update({
        "ready": True,
        "knn_cols": knn_cols,
        "scaler": scaler,
        "knn_clf": knn_clf,
        "labels": np.array(labels),
        "nn_non_addicted": nn_non_addicted,
        "non_addicted_df": non_addicted_df.reset_index(drop=True),
    })
    return _KNN_CACHE


def get_knn_insights(profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Phân loại kiểu người dùng & gợi ý cá nhân hóa từ k=7 láng giềng gần nhất."""
    cache = _ensure_knn_models()
    if not cache:
        return None

    knn_cols = cache["knn_cols"]
    user_vec = np.array([[
        float(profile["daily_screen_time_hours"]),
        float(profile["sleep_hours"]),
        float(profile["social_media_hours"]),
        float(profile.get("weekend_screen_time", profile["daily_screen_time_hours"])),
    ]])
    user_scaled = cache["scaler"].transform(user_vec)

    knn_pred_id = str(cache["knn_clf"].predict(user_scaled)[0])
    _, neighbor_indices = cache["knn_clf"].kneighbors(user_scaled, n_neighbors=7)
    neighbor_labels = cache["labels"][neighbor_indices[0]].tolist()
    counts = Counter(neighbor_labels)
    knn_conf_pct = round((counts[knn_pred_id] / 7.0) * 100, 1)

    non_addicted_benchmark = None
    if cache["nn_non_addicted"] is not None:
        _, na_idx = cache["nn_non_addicted"].kneighbors(user_scaled, n_neighbors=7)
        peers = cache["non_addicted_df"].iloc[na_idx[0]]
        avg_screen = round(float(peers["daily_screen_time_hours"].mean()), 1)
        avg_social = round(float(peers["social_media_hours"].mean()), 1)
        avg_sleep = round(float(peers["sleep_hours"].mean()), 1)
        avg_weekend = round(float(peers["weekend_screen_time"].mean()), 1)
        non_addicted_benchmark = {
            "neighbor_count": 7,
            "avg_screen_time_hours": avg_screen,
            "avg_social_media_hours": avg_social,
            "avg_sleep_hours": avg_sleep,
            "avg_weekend_screen_hours": avg_weekend,
            "recommendation": (
                f"Những người có hồ sơ gần giống bạn nhưng kiểm soát tốt điện thoại (Không nghiện) "
                f"thường giữ tổng Screen Time quanh {avg_screen}h/ngày, mạng xã hội dưới {avg_social}h/ngày "
                f"và ngủ khoảng {avg_sleep}h/đêm."
            ),
        }

    return {
        "k": 7,
        "features_used": knn_cols,
        "knn_primary_id": knn_pred_id,
        "knn_primary_name": PERSONALITY_CATALOG[knn_pred_id]["name_vi"],
        "knn_confidence_pct": knn_conf_pct,
        "non_addicted_benchmark": non_addicted_benchmark,
    }


def classify_personality(profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Phân loại nhóm hành vi theo quy tắc từ các biến thực tế của dataset."""
    required_keys = ["daily_screen_time_hours", "sleep_hours", "social_media_hours"]
    if not profile or any(profile.get(k) is None for k in required_keys):
        return {
            "status": "insufficient_data",
            "message": "Chưa đủ dữ liệu để phân loại hành vi",
            "profiles": list(PERSONALITY_CATALOG.values()),
        }

    screen = float(profile["daily_screen_time_hours"])
    weekend = float(profile.get("weekend_screen_time", screen))
    sleep = float(profile["sleep_hours"])
    social = float(profile["social_media_hours"])
    gaming = float(profile.get("gaming_hours", 0.0))
    phone_free = float(profile.get("phone_free_time_per_day", 2))
    stress = str(profile.get("stress_level", "Medium"))
    impact = str(profile.get("academic_work_impact", "No"))
    meals = str(profile.get("phone_usage_during_meals", "Sometimes"))
    conv = str(profile.get("phone_usage_during_conversations", "Sometimes"))
    phantom = str(profile.get("phantom_notification_experience", "Sometimes"))

    scores: Dict[str, float] = {
        "night_owl": 0.0,
        "notification_hunter": 0.0,
        "procrastinator": 0.0,
        "social_scroller": 0.0,
        "balanced_user": 0.0,
    }

    # A. Night Owl
    if sleep < 6.5:
        scores["night_owl"] += 45
    elif sleep < 7.0:
        scores["night_owl"] += 25
    if screen >= 8.0:
        scores["night_owl"] += 25
    elif screen >= 6.5:
        scores["night_owl"] += 15
    if weekend >= 9.5:
        scores["night_owl"] += 20

    # B. Notification Hunter
    if phantom in ("Often", "Very Often"):
        scores["notification_hunter"] += 40
    elif phantom == "Sometimes":
        scores["notification_hunter"] += 18
    if meals in ("Often", "Always"):
        scores["notification_hunter"] += 25
    if conv in ("Often", "Always"):
        scores["notification_hunter"] += 25
    if social >= 2.5:
        scores["notification_hunter"] += 10

    # C. Procrastinator
    if impact == "Yes":
        scores["procrastinator"] += 40
    if screen >= 7.5:
        scores["procrastinator"] += 25
    if gaming >= 1.5:
        scores["procrastinator"] += 20
    if stress == "High":
        scores["procrastinator"] += 15

    # D. Social Scroller
    if social >= 3.5:
        scores["social_scroller"] += 45
    elif social >= 2.5:
        scores["social_scroller"] += 25
    if screen >= 7.0:
        scores["social_scroller"] += 25
    if phone_free <= 2:
        scores["social_scroller"] += 25

    # E. Balanced User
    if screen <= 6.0:
        scores["balanced_user"] += 35
    elif screen <= 7.0:
        scores["balanced_user"] += 18
    if sleep >= 7.0:
        scores["balanced_user"] += 25
    if impact == "No":
        scores["balanced_user"] += 20
    if phone_free >= 3:
        scores["balanced_user"] += 20

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    primary_id, primary_score = ranked[0]
    secondary_id, secondary_score = ranked[1]

    # Chỉ định đặc điểm phụ nếu điểm phụ đáng kể (>= 35) và không phải balanced khi nhóm chính là nhóm nguy cơ
    secondary_profile = None
    if secondary_score >= 35 and not (primary_id != "balanced_user" and secondary_id == "balanced_user"):
        secondary_profile = {
            "id": secondary_id,
            "code": PERSONALITY_CATALOG[secondary_id]["code"],
            "name_vi": PERSONALITY_CATALOG[secondary_id]["name_vi"],
            "score": round(min(100.0, secondary_score), 1),
        }

    attention_factors: List[str] = []
    if screen >= 7.5:
        attention_factors.append(f"Thời gian dùng màn hình/ngày cao ({screen}h)")
    if sleep < 6.8:
        attention_factors.append(f"Thời lượng ngủ thấp ({sleep}h/ngày)")
    if social >= 2.5:
        attention_factors.append(f"Thời gian mạng xã hội cao ({social}h/ngày)")
    if impact == "Yes":
        attention_factors.append("Có dấu hiệu ảnh hưởng đến học tập / công việc")
    if meals in ("Often", "Always") or conv in ("Often", "Always"):
        attention_factors.append("Thường xuyên dùng điện thoại khi ăn hoặc trò chuyện")
    if not attention_factors:
        attention_factors.append("Các chỉ số hành vi chính đang ở ngưỡng cân bằng.")

    knn_info = get_knn_insights(profile)
    # Tích hợp mô hình KNN (k = 7) vào phân loại 5 kiểu người dùng chính
    effective_primary_id = knn_info["knn_primary_id"] if knn_info else primary_id

    return {
        "status": "ok",
        "primary_id": effective_primary_id,
        "primary_score": round(min(100.0, primary_score), 1),
        "secondary": secondary_profile,
        "scores": {k: round(min(100.0, v), 1) for k, v in scores.items()},
        "attention_factors": attention_factors,
        "knn_analysis": knn_info,
        "profiles": list(PERSONALITY_CATALOG.values()),
        "disclaimer": "Phân loại này kết hợp mô hình KNN (k = 7) trên 4 chỉ số hành vi cốt lõi, không phải chẩn đoán tâm lý hay bệnh lý nghiện.",
    }
