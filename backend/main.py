"""Điểm khởi chạy Backend FastAPI cho SmartLife AI."""
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api.challenge import router as challenge_router
from api.dataset import router as dataset_router
from api.evaluation import router as evaluation_router
from api.prediction import router as prediction_router
from api.simulation import router as simulation_router
from models.model_loader import registry

app = FastAPI(
    title="SmartLife AI Backend API",
    description="API dự đoán, mô phỏng và phân tích hành vi sử dụng điện thoại thông minh.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction_router)
app.include_router(simulation_router)
app.include_router(dataset_router)
app.include_router(evaluation_router)
app.include_router(challenge_router)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "models_connected": registry.loaded,
        "missing_files": registry.missing_files,
        "feature_count": len(registry.feature_columns),
    }


# Phục vụ trực tiếp giao diện Frontend đã build (hỗ trợ cả frontend/dist và dist ở thư mục gốc)
_ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = (
    _ROOT_DIR / "frontend" / "dist"
    if (_ROOT_DIR / "frontend" / "dist").exists()
    else _ROOT_DIR / "dist"
)
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    return {
        "message": "Frontend chưa được build. Hãy chạy `npm run build` trong thư mục frontend hoặc truy cập Vite ở cổng 5173."
    }
