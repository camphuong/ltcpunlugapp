# Unplug – Smartphone Addiction Test & Digital Detox Challenge

> *"Less Screen, More Life." – Ít màn hình hơn, nhiều cuộc sống hơn.*

Ứng dụng web AI đánh giá nguy cơ sử dụng điện thoại thông minh mất kiểm soát và xây dựng thử thách cai nghiện điện thoại (Digital Detox) cá nhân hóa, kết nối trực tiếp với 3 mô hình Machine Learning đã huấn luyện trên bộ dữ liệu `Smartphone Addiction.csv` (691.369 bản ghi).

## Kiến trúc & Công nghệ

- **Frontend:** React 18, Vite, TypeScript, Tailwind CSS, Recharts, Lucide Icons, React Router DOM
- **Backend:** Python 3.10, FastAPI, Pandas, NumPy, Scikit-learn, Joblib, SQLite (`smart_detox_ai.db`)
- **Machine Learning Models (đã huấn luyện sẵn):**
  1. `Logistic Regression` → Phân loại `addicted_label` (kèm xác suất `predict_proba`)
  2. `Random Forest` → Phân loại `addicted_label` (kèm xác suất `predict_proba` & Feature Importance)
  3. `Linear Regression` → Dự đoán định lượng `daily_screen_time_hours` (giờ/ngày) từ `weekend_screen_time`

## 5 Trang chính của Ứng dụng

1. **Trang chủ (`/`)**: Tổng quan hệ thống, trạng thái kết nối 3 mô hình AI, hướng dẫn quy trình 2 bước.
2. **Kiểm tra AI (`/test`)**:
   - *Personal Test*: Nhập 18 thông số hành vi thực tế từ schema dataset.
   - *Random Profile Test*: Nút **Generate Random Profile / Generate Again** lấy mẫu từ phân bố dữ liệu thật.
   - *AI Prediction*: Nút **Analyze My Addiction Risk** gọi `POST /api/predict` chạy 3 mô hình và chuyển sang tạo thử thách.
3. **Thử thách cai nghiện (`/challenge`)**: Sinh kế hoạch 7 / 14 / 30 ngày cá nhân hóa từ hồ sơ và kết quả AI (`POST /api/challenge/generate`), đánh dấu hoàn thành nhiệm vụ hằng ngày kèm ghi chú (`POST /api/challenge/complete`).
4. **Tiến độ (`/progress`)**: Theo dõi ngày hiện tại, phần trăm tiến độ, streak, lịch hoàn thành, huy hiệu thành tích (`GET /api/challenge/progress`) và **Đánh giá cuối thử thách (Before vs After)** (`POST /api/challenge/final-assessment`).
5. **Cài đặt (`/settings`)**: Kiểm tra trạng thái backend/model (`GET /api/health`), lưu trữ SQLite cục bộ và đặt lại dữ liệu thử thách (`DELETE /api/challenge/reset`).

## API Backend

- `GET /api/health`: Kiểm tra trạng thái server và 3 mô hình.
- `GET /api/features`: Trả về schema 18 biến đầu vào thực tế.
- `POST /api/random-profile`: Tạo hồ sơ ngẫu nhiên từ phân bố dữ liệu.
- `POST /api/predict`: Chạy Logistic Regression, Random Forest và Linear Regression.
- `POST /api/challenge/generate`: Tạo kế hoạch thử thách cá nhân hóa.
- `POST /api/challenge/complete`: Ghi nhận hoàn thành nhiệm vụ hằng ngày.
- `GET /api/challenge/progress`: Lấy tiến độ, streak và thành tích.
- `POST /api/challenge/final-assessment`: Đánh giá lại cuối thử thách và so sánh Before vs After.
- `DELETE /api/challenge/reset`: Xóa dữ liệu thử thách hiện tại trong SQLite.

## Hướng dẫn chạy Local (Windows)

### 1. Chạy Backend (FastAPI)

```powershell
cd "d:\Học máy\smartlife_ai\backend"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Tài liệu API Swagger UI: `http://127.0.0.1:8000/docs`

### 2. Chạy nhanh trên Windows (1 cổng duy nhất `8000`, không cần Antigravity)

Nhấp đúp vào file `start_unplug.bat` trong thư mục `smartlife_ai/`, sau đó truy cập:
- Web App & API: `http://127.0.0.1:8000`

### 3. Deploy lên Cloud (Render / Railway) để có link công khai 24/7

Dự án đã cấu hình sẵn `render.yaml` và `Dockerfile` để chạy cả Frontend + Backend trên cùng 1 link duy nhất:
1. Đưa thư mục `smartlife_ai` (bao gồm `frontend/dist` và `backend/models/artifacts`) lên **GitHub**.
2. Vào **Render.com** → **New +** → **Web Service** (hoặc **Blueprint**), kết nối repo GitHub vừa tạo.
3. Cấu hình (nếu tạo Web Service thủ công):
   - **Runtime:** `Python 3` (hoặc `Docker` dùng sẵn `Dockerfile`)
   - **Build Command:** `pip install -r backend/requirements.txt`
   - **Start Command:** `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Nhấn **Deploy** → nhận link công khai dạng `https://unplug-app.onrender.com` chạy đầy đủ cả giao diện lẫn 3 mô hình AI.

