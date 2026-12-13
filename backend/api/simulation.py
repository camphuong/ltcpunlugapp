"""Router mô phỏng What-If (/api/simulate)."""
from fastapi import APIRouter, HTTPException

from schemas.prediction_schema import SimulationRequest
from services.simulation_service import simulate_behavior

router = APIRouter(prefix="/api", tags=["Simulation"])


@router.post("/simulate")
def simulate_endpoint(payload: SimulationRequest):
    try:
        return simulate_behavior(payload.current.model_dump(), payload.simulated.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi mô phỏng: {exc}") from exc
