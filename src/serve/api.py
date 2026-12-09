"""REST API for the congestion model (FastAPI).

    uvicorn src.serve.api:app --reload      # docs at http://127.0.0.1:8000/docs

REST in one sentence: resources are URLs, the HTTP method says what to do
(GET = read, POST = create/compute), every request is stateless and carries
everything the server needs, answers are JSON with a status code.
Pydantic models validate input from the type hints and FastAPI generates the
OpenAPI documentation automatically.
"""
from __future__ import annotations

from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.serve import service

app = FastAPI(title="BKK Traffic Pulse API", version="1.0",
              description="Congestion levels for 100 Bangkok CCTV locations")


class PredictRequest(BaseModel):
    camera_id: int = Field(..., examples=[137])
    time: datetime = Field(..., examples=["2026-09-04T18:00:00"])
    rain_mm: float = Field(0.0, ge=0, le=200, description="expected rain in that hour")


class PredictResponse(BaseModel):
    camera_id: int
    time: str
    rain_mm: float
    level: str
    probabilities: dict[str, float]
    model: str


def _check(camera_id: int) -> None:
    if camera_id not in service.camera_ids():
        raise HTTPException(status_code=404, detail=f"camera {camera_id} not found")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/cameras")
def cameras(search: str | None = None, limit: int = Query(20, ge=1, le=100)) -> list[dict]:
    """List cameras, optionally filtered by name or district (query parameter)."""
    return service.list_cameras(search, limit)


@app.get("/cameras/{camera_id}/profile")
def profile(camera_id: int, weekend: bool = False) -> list[dict]:
    """Average traffic by hour for one camera (path parameter = the resource)."""
    _check(camera_id)
    return service.hourly_profile(camera_id, weekend)


@app.get("/hotspots")
def hotspots(hour: int = Query(..., ge=0, le=23), weekend: bool = False,
             n: int = Query(10, ge=1, le=50)) -> list[dict]:
    return service.hotspots(hour, weekend, n)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict:
    _check(req.camera_id)
    return service.predict(req.camera_id, req.time, req.rain_mm)
