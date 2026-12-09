"""MCP server: lets an AI assistant (Claude Desktop, Cursor, ChatGPT ...) use our data.

    python -m src.serve.mcp_server               # stdio transport

MCP roles: the *host* is the chat app, its *MCP client* connects to this
*server*, which offers three kinds of primitives:
  tools     - actions the model may call (predict, rank hotspots ...)
  resources - read-only context (the dataset schema)
  prompts   - reusable templates (a traffic briefing)
Unlike REST, the model discovers these at run time from names, type hints and
docstrings and decides itself what to call. Because a model - not a human -
chooses the arguments, every argument is validated against an allowlist.
Our numbers come from pandas/the trained model; the LLM only explains them.
"""
from __future__ import annotations

from fastmcp import FastMCP

from src.serve import service

mcp = FastMCP("bkk-traffic-pulse")


def _valid_camera(camera_id: int) -> int:
    if camera_id not in service.camera_ids():
        raise ValueError(f"unknown camera_id {camera_id}; use search_cameras first")
    return camera_id


@mcp.tool
def search_cameras(query: str = "", limit: int = 10) -> list[dict]:
    """Find Bangkok CCTV cameras by road/place name or district (e.g. 'Ratchada')."""
    return service.list_cameras(query or None, min(max(limit, 1), 50))


@mcp.tool
def camera_hourly_profile(camera_id: int, weekend: bool = False) -> list[dict]:
    """Average vehicles, PCU and congestion index (0-1) per hour for one camera."""
    return service.hourly_profile(_valid_camera(camera_id), weekend)


@mcp.tool
def top_hotspots(hour: int, weekend: bool = False, n: int = 10) -> list[dict]:
    """Cameras that are most congested (relative to their own normal) at a given hour."""
    if not 0 <= hour <= 23:
        raise ValueError("hour must be 0-23")
    return service.hotspots(hour, weekend, min(max(n, 1), 30))


@mcp.tool
def predict_congestion(camera_id: int, time: str, rain_mm: float = 0.0) -> dict:
    """Predict Low/Medium/High congestion for a camera at an ISO time, e.g. '2026-09-04T18:00'."""
    if not 0 <= rain_mm <= 200:
        raise ValueError("rain_mm must be between 0 and 200")
    return service.predict(_valid_camera(camera_id), time, rain_mm)


@mcp.resource("bkk://schema")
def schema() -> str:
    """Columns of the analysis table so the model knows what the numbers mean."""
    return ("slots table: one row per camera per 10 minutes (06:00-22:00). n_vehicle = moving vehicles "
            "detected; pcu = passenger-car units; occupancy = share of road area covered; "
            "ci = congestion index = percentile of pcu within the camera's own week; "
            "level = Low (<40th pct) / Medium / High (>80th pct).")


@mcp.prompt
def traffic_briefing(place: str) -> str:
    """Template: a short traffic briefing for a place."""
    return (f"Find cameras near '{place}' with search_cameras, get their weekday hourly "
            "profiles, and write a 5-sentence briefing: worst hours, best time to travel, "
            "and how rain changes the prediction. Quote the numbers you used.")


if __name__ == "__main__":
    mcp.run()
