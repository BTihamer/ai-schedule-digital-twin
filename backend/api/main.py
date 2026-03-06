from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
from uuid import uuid4

from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from optimization.genetic import optimize_scenario, optimize_scenario_nsga2

from api.models import (
    ComparisonResponse,
    OptimizationResponse,
    Scenario,
    StoredScenario,
)

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "scenarios.json"
)


app = FastAPI(title="Digital Twin API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_store() -> list[dict]:
    if not DATA_PATH.exists():
        return []
    raw = DATA_PATH.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    return json.loads(raw)


def save_store(store: list[dict]) -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(
        json.dumps(store, indent=2),
        encoding="utf-8",
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/scenario", response_model=StoredScenario)
def create_scenario(scenario: Scenario) -> StoredScenario:
    now = datetime.now(timezone.utc).isoformat()
    stored = StoredScenario(
        scenarioId=str(uuid4()),
        receivedAt=now,
        scenario=scenario,
    )

    store = load_store()
    store.append(stored.model_dump())
    save_store(store)
    return stored


@app.post("/api/optimize", response_model=OptimizationResponse)
def optimize(scenario: Scenario) -> OptimizationResponse:
    errors = _validate_scenario(scenario)
    if errors:
        raise HTTPException(status_code=400, detail=errors)
    return optimize_scenario(scenario, init_method=scenario.initMethod or "random")


def _validate_scenario(scenario: Scenario) -> list[str]:
    """Shared validation logic for optimize and compare endpoints."""
    errors: list[str] = []
    if not scenario.startDate:
        errors.append("startDate is required.")
    if scenario.numDays < 1:
        errors.append("numDays must be >= 1.")
    if scenario.numRooms < 1:
        errors.append("numRooms must be >= 1.")

    start_date = None
    if scenario.startDate:
        try:
            start_date = datetime.fromisoformat(
                f"{scenario.startDate}T00:00:00"
            ).date()
        except ValueError:
            errors.append("startDate must be YYYY-MM-DD.")

    op_start = None
    op_end = None
    try:
        op_start = datetime.strptime(scenario.operatingStartTime, "%H:%M")
        op_end = datetime.strptime(scenario.operatingEndTime, "%H:%M")
        if op_end <= op_start:
            errors.append("operatingEndTime must be after operatingStartTime.")
    except ValueError:
        errors.append("Operating hours must be in HH:MM format.")

    end_date = None
    if start_date:
        end_date = start_date + timedelta(days=scenario.numDays - 1)

    for surgery in scenario.surgeries:
        if not surgery.date:
            errors.append(f"surgery {surgery.id} is missing date.")
            continue
        try:
            surgery_date = datetime.fromisoformat(
                f"{surgery.date}T00:00:00"
            ).date()
        except ValueError:
            errors.append(f"surgery {surgery.id} date must be YYYY-MM-DD.")
            continue
        if start_date and end_date:
            if surgery_date < start_date or surgery_date > end_date:
                errors.append(f"surgery {surgery.id} date outside range.")
        if surgery.durationMinutes <= 0:
            errors.append(f"surgery {surgery.id} duration must be > 0.")
        if surgery.estimatedStaff < 1:
            errors.append(f"surgery {surgery.id} estimatedStaff must be >= 1.")
        if op_start and op_end:
            window_minutes = (
                op_end.hour * 60 + op_end.minute
                - op_start.hour * 60 - op_start.minute
            )
            if window_minutes > 0 and surgery.durationMinutes > window_minutes:
                errors.append(
                    f"surgery {surgery.id} duration exceeds operating hours."
                )

    for entry in scenario.roomAvailability:
        if not entry.date:
            errors.append("roomAvailability date is required.")
            continue
        try:
            _ = datetime.fromisoformat(f"{entry.date}T00:00:00").date()
        except ValueError:
            errors.append("roomAvailability date must be YYYY-MM-DD.")
        if entry.roomsAvailable < 0:
            errors.append("roomAvailability roomsAvailable must be >= 0.")
        if entry.roomsAvailable > scenario.numRooms:
            errors.append("roomAvailability roomsAvailable cannot exceed numRooms.")

    for entry in scenario.roomEquipment:
        if entry.roomId < 1 or entry.roomId > scenario.numRooms:
            errors.append("roomEquipment roomId out of range.")

    return errors


@app.post("/api/compare", response_model=ComparisonResponse)
def compare(scenario: Scenario) -> ComparisonResponse:
    errors = _validate_scenario(scenario)
    if errors:
        raise HTTPException(status_code=400, detail=errors)

    # Run all three algorithms concurrently (numpy releases the GIL)
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_random = ex.submit(optimize_scenario, scenario, 42, "random")
        f_heuristic = ex.submit(optimize_scenario, scenario, 42, "heuristic")
        f_nsga2 = ex.submit(optimize_scenario_nsga2, scenario, 42)
    return ComparisonResponse(
        random=f_random.result(),
        heuristic=f_heuristic.result(),
        nsga2=f_nsga2.result(),
    )
