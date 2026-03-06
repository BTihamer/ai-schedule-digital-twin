"""Smoke tests — verify the optimisers run end-to-end without crashing."""
import sys
from pathlib import Path

# Make sure the backend package root is importable when running pytest from
# the project root or from the backend directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.models import Scenario, SurgeryInput
from optimization.genetic import optimize_scenario, optimize_scenario_nsga2

# ---------------------------------------------------------------------------
# Minimal fixture
# ---------------------------------------------------------------------------

SCENARIO = Scenario(
    numRooms=2,
    numDays=1,
    startDate="2025-01-01",
    operatingStartTime="08:00",
    operatingEndTime="16:00",
    urgencyRate=0.2,
    population=10,
    generations=5,
    surgeries=[
        SurgeryInput(
            id="S1",
            date="2025-01-01",
            durationMinutes=60,
            urgency="medium",
            surgeonName="Dr. A",
            specialty="General",
            estimatedStaff=3,
        ),
        SurgeryInput(
            id="S2",
            date="2025-01-01",
            durationMinutes=90,
            urgency="high",
            surgeonName="Dr. B",
            specialty="Cardiology",
            estimatedStaff=4,
        ),
    ],
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _check_response(result, label: str) -> None:
    assert result.stats.bestFitness >= 0, f"{label}: bestFitness should be >= 0"
    assert result.stats.avgFitness >= 0, f"{label}: avgFitness should be >= 0"
    assert result.stats.population > 0, f"{label}: population should be > 0"
    assert len(result.schedule.surgeries) == len(SCENARIO.surgeries), (
        f"{label}: all surgeries should be scheduled"
    )
    assert len(result.stats.convergence) > 0, f"{label}: convergence should have data"
    assert result.stats.initFitness >= 0, f"{label}: initFitness should be >= 0"


def test_random_init():
    result = optimize_scenario(SCENARIO, seed=1, init_method="random")
    _check_response(result, "random")


def test_heuristic_init():
    result = optimize_scenario(SCENARIO, seed=1, init_method="heuristic")
    _check_response(result, "heuristic")


def test_nsga2():
    result = optimize_scenario_nsga2(SCENARIO, seed=1)
    _check_response(result, "nsga2")
    assert len(result.pareto) > 0, "nsga2: pareto front should not be empty"


def test_empty_surgeries():
    empty = SCENARIO.model_copy(update={"surgeries": []})
    for fn in (
        lambda: optimize_scenario(empty, seed=1, init_method="random"),
        lambda: optimize_scenario_nsga2(empty, seed=1),
    ):
        result = fn()
        assert result.schedule.surgeries == []
