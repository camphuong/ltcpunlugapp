"""Tạo thử thách cai nghiện điện thoại cá nhân hóa và tính tiến độ."""
from datetime import datetime
from typing import Any, Dict, List

from services.challenge_db import (
    add_challenge_task,
    create_challenge_record,
    delete_challenge_task,
    get_active_challenge,
    get_completed_challenges_summary,
    get_task_info,
    save_final_assessment_db,
    update_challenge_task_title,
    update_task_completion,
)
from services.personality_service import get_knn_insights
from services.prediction_service import predict_weekend_screen_time, run_all_predictions


def generate_personalized_challenge(
    profile: Dict[str, Any],
    duration_days: int = 7,
    goal: str = "Cân bằng thời gian sử dụng điện thoại",
    client_id: str = "default",
) -> Dict[str, Any]:
    """Sinh kế hoạch thử thách 7 / 14 / 30 ngày dựa trên các feature thật của dataset."""
    if duration_days not in (7, 14, 30):
        raise ValueError("Thời lượng thử thách phải là 7, 14 hoặc 30 ngày.")

    prediction = run_all_predictions(profile)
    daily_screen = float(profile["daily_screen_time_hours"])
    weekend_forecast = predict_weekend_screen_time(daily_screen)
    pred_weekend = float(weekend_forecast["predicted_weekend_hours"])
    knn_info = get_knn_insights(profile)
    knn_bench = (knn_info or {}).get("non_addicted_benchmark") or {}
    social = float(profile["social_media_hours"])
    sleep = float(profile["sleep_hours"])
    notif = int(profile.get("notifications_per_day", 150))
    gaming = float(profile["gaming_hours"])

    tasks: List[Dict[str, Any]] = []
    for day in range(1, duration_days + 1):
        day_tasks = []
        # Nhiệm vụ 1: Screen time (ưu tiên nhắc nhở cuối tuần ở ngày 6, 7 theo dự báo Linear Regression)
        if day % 7 in (6, 0) and pred_weekend >= daily_screen + 0.5:
            target_wk = max(3.5, round(pred_weekend - 0.8, 1))
            day_tasks.append(
                f"Thử thách cuối tuần: Giữ Screen Time Thứ 7–CN dưới {target_wk}h (dự báo Linear Regression ~{pred_weekend:.1f}h)"
            )
        elif daily_screen >= 8.0:
            step_cut = 30 if day <= 3 else (45 if day <= 7 else 60)
            day_tasks.append(f"Giảm {step_cut} phút Screen Time so với mức nền ({daily_screen}h/ngày)")
        else:
            day_tasks.append(f"Duy trì Screen Time dưới {max(3.0, round(daily_screen - 0.5, 1))}h/ngày")

        # Nhiệm vụ 2: Giấc ngủ / ban đêm (kết hợp ngưỡng láng giềng KNN nếu có)
        target_sleep = knn_bench.get("avg_sleep_hours", 7.0)
        if sleep < 6.8:
            day_tasks.append(f"Ngưng dùng điện thoại 30 phút trước giờ ngủ để hướng tới {target_sleep}h ngủ/đêm")
        else:
            day_tasks.append("Giữ thói quen không cầm điện thoại 30 phút đầu sau khi thức dậy")

        # Nhiệm vụ 3: Mạng xã hội / Game / Thông báo
        if social >= 2.5:
            target_soc = min(max(1.0, round(social - 0.8, 1)), knn_bench.get("avg_social_media_hours", 2.0))
            day_tasks.append(f"Giới hạn mạng xã hội dưới {target_soc}h; thay bằng đi bộ hoặc đọc sách")
        elif gaming >= 1.5:
            day_tasks.append(f"Đặt hẹn giờ chơi game tối đa {max(0.5, round(gaming - 0.5, 1))}h/ngày")
        elif notif >= 140:
            day_tasks.append("Tắt thông báo đẩy của các ứng dụng giải trí không khẩn cấp")
        else:
            day_tasks.append("Dành 45 phút học tập hoặc làm việc tập trung không chạm điện thoại")

        # Nhiệm vụ 4: Ghi nhận cuối ngày
        day_tasks.append("Theo dõi và ghi nhận tổng Screen Time vào cuối ngày")

        for title in day_tasks:
            tasks.append({"day_number": day, "task_title": title})

    cid = create_challenge_record(
        duration_days=duration_days,
        goal=goal,
        initial_profile=profile,
        initial_prediction=prediction,
        daily_tasks=tasks,
        client_id=client_id,
    )
    return get_challenge_progress(cid, client_id=client_id)


def _compute_unlocked_day(tasks: List[Dict[str, Any]], duration_days: int) -> int:
    """Mỗi ngày thực tế chỉ được phép thực hiện nhiệm vụ của đúng 1 ngày trong mục tiêu."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    by_day: Dict[int, List[Dict[str, Any]]] = {}
    for t in tasks:
        by_day.setdefault(t["day_number"], []).append(t)

    days_completed_today: List[int] = []
    days_worked_today: List[int] = []
    first_incomplete_day = duration_days

    found_incomplete = False
    for d in sorted(by_day.keys()):
        d_tasks = by_day[d]
        done_cnt = sum(1 for t in d_tasks if t["completed"])
        is_done = len(d_tasks) > 0 and done_cnt == len(d_tasks)
        if not is_done and not found_incomplete:
            first_incomplete_day = d
            found_incomplete = True

        worked_today = any((t.get("completed_at") or "")[:10] == today_str for t in d_tasks if t["completed"])
        if worked_today:
            days_worked_today.append(d)
            if is_done:
                last_date = max((t.get("completed_at") or "")[:10] for t in d_tasks if t["completed"])
                if last_date == today_str:
                    days_completed_today.append(d)

    if days_completed_today:
        return min(days_completed_today)
    if days_worked_today:
        return min(days_worked_today)
    return first_incomplete_day


def get_challenge_progress(challenge_id: int | None = None, client_id: str = "default") -> Dict[str, Any]:
    garden = get_completed_challenges_summary(client_id)
    ch = get_active_challenge(client_id)
    if not ch:
        return {"has_active": False, "garden": garden}

    tasks = ch["tasks"]
    total_tasks = len(tasks)
    completed_tasks = sum(1 for t in tasks if t["completed"])
    progress_pct = round((completed_tasks / total_tasks) * 100, 1) if total_tasks else 0.0

    # Tính số ngày hoàn thành (ít nhất 1 nhiệm vụ hoặc toàn bộ nhiệm vụ của ngày đó)
    by_day: Dict[int, List[Dict[str, Any]]] = {}
    for t in tasks:
        by_day.setdefault(t["day_number"], []).append(t)

    day_summary = []
    completed_days = 0
    streak = 0
    for d in sorted(by_day.keys()):
        d_tasks = by_day[d]
        done_cnt = sum(1 for t in d_tasks if t["completed"])
        is_day_done = done_cnt == len(d_tasks) and len(d_tasks) > 0
        if is_day_done:
            completed_days += 1
            streak += 1
        else:
            if done_cnt == 0 and completed_days > 0:
                streak = 0
        day_summary.append({
            "day": d,
            "done": done_cnt,
            "total": len(d_tasks),
            "completed": is_day_done,
        })

    current_day = min(ch["duration_days"], completed_days + 1)
    unlocked_day = _compute_unlocked_day(tasks, ch["duration_days"])
    achievements = []
    if completed_tasks >= 1:
        achievements.append("Khởi động thành công")
    if streak >= 3:
        achievements.append("Chuỗi 3 ngày kiên trì")
    if streak >= 7:
        achievements.append("Hoàn thành chuỗi 7 ngày")
    if completed_days >= ch["duration_days"]:
        achievements.append(f"Về đích {ch['duration_days']} ngày Digital Detox")

    return {
        "has_active": True,
        "garden": garden,
        "suggested_tasks": _build_suggested_tasks(ch["initial_profile"]),
        "weekend_forecast": predict_weekend_screen_time(float(ch["initial_profile"].get("daily_screen_time_hours", 7.0))),
        "knn_insights": get_knn_insights(ch["initial_profile"]),
        "challenge": {
            "id": ch["id"],
            "created_at": ch["created_at"],
            "duration_days": ch["duration_days"],
            "goal": ch["goal"],
            "status": ch["status"],
            "current_day": current_day,
            "unlocked_day": unlocked_day,
            "completed_days": completed_days,
            "completed_tasks": completed_tasks,
            "total_tasks": total_tasks,
            "progress_pct": progress_pct,
            "streak": streak,
            "achievements": achievements,
            "day_summary": day_summary,
            "tasks": tasks,
            "initial_profile": ch["initial_profile"],
            "initial_prediction": ch["initial_prediction"],
            "final_profile": ch["final_profile"],
            "final_prediction": ch["final_prediction"],
        },
    }


def _build_suggested_tasks(profile: Dict[str, Any]) -> List[str]:
    suggestions = [
        "Không sử dụng điện thoại trong 30 phút đầu sau khi thức dậy",
        "Không cầm điện thoại trong suốt bữa ăn",
        "Dành 45 phút học tập hoặc làm việc tập trung (bật chế độ Không làm phiền)",
        "Đọc sách giấy hoặc viết nhật ký 20 phút thay vì lướt màn hình",
        "Đi bộ hoặc vận động ngoài trời 20 phút không mang điện thoại",
    ]
    if float(profile.get("sleep_hours", 7)) < 7.0:
        suggestions.insert(0, "Đặt điện thoại xa giường ngủ và ngưng dùng 45 phút trước khi ngủ")
    if float(profile.get("social_media_hours", 2)) >= 2.5:
        suggestions.insert(0, "Giới hạn mạng xã hội tối đa 1,5 giờ/ngày bằng bộ đếm thời gian")
    if float(profile.get("gaming_hours", 1)) >= 1.5:
        suggestions.insert(0, "Đặt hẹn giờ chơi game tối đa 45 phút và dừng trước 22h")
    return suggestions


def add_custom_task(challenge_id: int, day_number: int, task_title: str, client_id: str = "default") -> Dict[str, Any]:
    if not task_title.strip():
        raise ValueError("Nội dung nhiệm vụ không được để trống.")
    add_challenge_task(challenge_id, day_number, task_title)
    return get_challenge_progress(client_id=client_id)


def edit_task_title(task_id: int, task_title: str, client_id: str = "default") -> Dict[str, Any]:
    if not task_title.strip():
        raise ValueError("Nội dung nhiệm vụ không được để trống.")
    update_challenge_task_title(task_id, task_title)
    return get_challenge_progress(client_id=client_id)


def remove_task(task_id: int, client_id: str = "default") -> Dict[str, Any]:
    delete_challenge_task(task_id)
    return get_challenge_progress(client_id=client_id)


def complete_challenge_task(task_id: int, completed: bool, note: str = "", client_id: str = "default") -> Dict[str, Any]:
    task = get_task_info(task_id)
    if not task or task["client_id"] != client_id:
        raise ValueError("Không tìm thấy nhiệm vụ.")
    ch = get_active_challenge(client_id)
    if ch and task["challenge_id"] == ch["id"]:
        unlocked_day = _compute_unlocked_day(ch["tasks"], ch["duration_days"])
        if task["day_number"] != unlocked_day:
            raise ValueError(
                f"Mỗi ngày thực tế chỉ thực hiện được nhiệm vụ của 1 ngày trong mục tiêu. Hôm nay bạn chỉ có thể thực hiện Ngày {unlocked_day}."
            )
    update_task_completion(task_id, completed, note)
    return get_challenge_progress(client_id=client_id)


def run_final_assessment(final_profile: Dict[str, Any], client_id: str = "default") -> Dict[str, Any]:
    ch = get_active_challenge(client_id)
    if not ch:
        raise ValueError("Chưa có thử thách nào đang hoạt động.")
    final_pred = run_all_predictions(final_profile)
    save_final_assessment_db(ch["id"], final_profile, final_pred)
    return get_challenge_progress(ch["id"], client_id=client_id)
