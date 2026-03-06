from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import math
import random

from api.models import (
    OptimizationResponse,
    ParetoPoint,
    Schedule,
    ScheduledSurgery,
    Scenario,
)


@dataclass
class Gene:
    room: int
    order_key: float


@dataclass
class Individual:
    genes: Dict[str, Gene]
    fitness: float
    metrics: Tuple[float, float, float]

# ── Fitness weights ────────────────────────────────────────────────────────────
# All terms are normalised to a comparable scale before weighting.
#
# "waiting_time" and "overtime" are divided by the number of scheduled surgeries
# inside _evaluate, converting them from total minutes to per-surgery averages
# (typical range 0–300 min).  Every other term is already a small count (0–25).
#
# Clinical priority (highest → lowest):
#   surgeon_conflict  – physically impossible; highest penalty
#   equipment         – patient safety; near-hard constraint
#   availability      – room is closed; near-hard constraint
#   overtime          – staff hours / legal; strong operational cost
#   urgency           – high-urgency cases should go first
#   waiting_time      – minimise idle time; operational quality
#   preference        – soft convenience constraint
WEIGHTS = {
    "waiting_time":     1.0,   # per avg wait minute per surgery
    "overtime":        20.0,   # per avg overtime minute per surgery
    "preference":      10.0,   # per unsatisfied room-preference (count)
    "availability":    12.0,   # per unavailable-room assignment (count)
    "urgency":          5.0,   # urgency × position_fraction sum (boosted by wait days)
    "equipment":       20.0,   # per missing required-equipment item (count)
    "surgeon_conflict": 30.0,  # per overlapping surgeon booking (count)
    "surgeon_hours":   15.0,   # per hour a surgeon exceeds daily cap
    "anesthesia":      25.0,   # per surgery without anesthesiologist coverage
    "icu":             18.0,   # per surgery without an available ICU bed
    "emergency_slot":   8.0,   # per surgery that encroaches the reserved OR emergency slot
}


def _parse_time_minutes(value: str) -> int:
    time = datetime.strptime(value, "%H:%M")
    return time.hour * 60 + time.minute


def _urgency_score(value: str) -> int:
    return {"low": 1, "medium": 2, "high": 3}.get(value, 1)


def _build_schedule(
    scenario: Scenario,
    genes: Dict[str, Gene],
) -> Tuple[Schedule, dict]:
    day_minutes = 24 * 60
    start_date = datetime.fromisoformat(
        f"{scenario.startDate}T00:00:00"
    ).date()
    op_start = _parse_time_minutes(
        scenario.operatingStartTime
    )
    op_end = _parse_time_minutes(scenario.operatingEndTime)

    availability_map = {
        entry.date: max(0, entry.roomsAvailable)
        for entry in scenario.roomAvailability
    }

    surgeries_by_date: Dict[str, List] = {}
    for surgery in scenario.surgeries:
        surgeries_by_date.setdefault(
            surgery.date, []
        ).append(surgery)

    scheduled: List[ScheduledSurgery] = []
    stats = {
        "waiting_time": 0.0,
        "overtime": 0.0,
        "preference_penalty": 0.0,
        "availability_penalty": 0.0,
        "equipment_penalty": 0.0,
        "surgeon_penalty": 0.0,
        "urgency_penalty": 0.0,
        "surgeon_hours_penalty": 0.0,
        "anesthesia_penalty": 0.0,
        "icu_penalty": 0.0,
        "emergency_slot_penalty": 0.0,
        "utilization": 0.0,
        "fairness": 1.0,
        "rooms_used": 0,
        "window_minutes": 0,
    }

    room_loads: List[float] = []

    equipment_map = {
        room.roomId: set(room.equipment)
        for room in scenario.roomEquipment
    }

    for date, surgeries in surgeries_by_date.items():
        surgery_date = datetime.fromisoformat(
            f"{date}T00:00:00"
        ).date()
        day_index = (surgery_date - start_date).days
        day_offset = day_index * day_minutes
        day_start = day_offset + op_start
        day_end = day_offset + op_end
        # Emergency slot: keep the last 30 min per room free for unplanned cases
        safe_day_end = day_end - (30 if scenario.reserveEmergencySlot else 0)

        rooms_for_day = min(
            max(1, scenario.numRooms),
            availability_map.get(
                date, scenario.numRooms
            ),
        )
        rooms_for_day = max(1, rooms_for_day)

        room_times = {
            room: day_start for room in range(rooms_for_day)
        }

        room_load = [0.0 for _ in range(rooms_for_day)]

        ordered = [
            (genes[surgery.id].order_key, surgery)
            for surgery in surgeries
        ]
        ordered.sort(key=lambda item: item[0])

        for _, surgery in ordered:
            gene = genes[surgery.id]
            preferred_room = gene.room % scenario.numRooms
            if preferred_room >= rooms_for_day:
                stats["availability_penalty"] += 1.0
                preferred_room = preferred_room % rooms_for_day

            duration = float(surgery.durationMinutes)

            def fits(room: int) -> bool:
                return room_times[room] + duration <= day_end

            chosen_room = preferred_room
            if not fits(preferred_room):
                fitting_rooms = [
                    room
                    for room in range(rooms_for_day)
                    if fits(room)
                ]
                if fitting_rooms:
                    chosen_room = min(
                        fitting_rooms, key=lambda r: room_times[r]
                    )
                else:
                    chosen_room = min(
                        range(rooms_for_day),
                        key=lambda r: room_times[r],
                    )

            if surgery.roomPreference:
                if surgery.roomPreference - 1 != chosen_room:
                    stats["preference_penalty"] += 1.0

            if surgery.requiredEquipment:
                available = equipment_map.get(chosen_room + 1, set())
                missing = [
                    item
                    for item in surgery.requiredEquipment
                    if item not in available
                ]
                stats["equipment_penalty"] += float(len(missing))

            start = room_times[chosen_room]
            end = start + duration
            if end > day_end:
                stats["overtime"] += end - day_end
            if end > safe_day_end:
                stats["emergency_slot_penalty"] += 1.0

            scheduled.append(
                ScheduledSurgery(
                    id=surgery.id,
                    room=chosen_room,
                    start=start,
                    duration=duration,
                    surgeonName=surgery.surgeonName,
                )
            )
            stats["waiting_time"] += max(0.0, start - day_start)
            room_load[chosen_room] += duration
            room_times[chosen_room] = end + scenario.turnaroundMinutes

        room_loads.extend(room_load)
        stats["rooms_used"] += rooms_for_day
        stats["window_minutes"] += max(1, op_end - op_start)

        # urgency penalty: higher urgency should be earlier
        daily_scheduled = [
            s
            for s in scheduled
            if date == _date_from_start(start_date, s.start)
        ]
        daily_scheduled.sort(key=lambda s: s.start)
        total = max(1, len(daily_scheduled))
        for idx, item in enumerate(daily_scheduled):
            source = next(
                s for s in surgeries if s.id == item.id
            )
            urgency_score = float(_urgency_score(source.urgency))
            # Boost urgency weight for patients who have been waiting too long
            waiting = source.waitingSinceDays
            if waiting is not None:
                if source.urgency == "high" and waiting > 3:
                    urgency_score *= 2.0
                elif source.urgency == "medium" and waiting > 14:
                    urgency_score *= 1.5
                elif source.urgency == "low" and waiting > 30:
                    urgency_score *= 1.2
            stats["urgency_penalty"] += urgency_score * (idx / total)

        # surgeon overlap penalty
        surgeon_map: Dict[str, List[ScheduledSurgery]] = {}
        for item in daily_scheduled:
            surgeon_map.setdefault(
                item.surgeonName, []
            ).append(item)
        for items in surgeon_map.values():
            items.sort(key=lambda s: s.start)
            for prev, current in zip(items, items[1:]):
                prev_end = prev.start + prev.duration
                if current.start < prev_end:
                    stats["surgeon_penalty"] += 1.0

        # Surgeon daily hours cap
        surgeon_minutes: Dict[str, float] = {}
        for item in daily_scheduled:
            surgeon_minutes[item.surgeonName] = (
                surgeon_minutes.get(item.surgeonName, 0.0) + item.duration
            )
        for total_min in surgeon_minutes.values():
            if total_min > scenario.surgeonMaxDailyMinutes:
                stats["surgeon_hours_penalty"] += (
                    total_min - scenario.surgeonMaxDailyMinutes
                ) / 60.0

        # Anesthesiologist concurrent capacity (sweep-line)
        anesthesia_events: List[Tuple[float, int]] = []
        for item in daily_scheduled:
            anesthesia_events.append((item.start, +1))
            anesthesia_events.append((item.start + item.duration, -1))
        anesthesia_events.sort()
        active = 0
        for _, delta in anesthesia_events:
            if delta == +1:
                active += 1
                if active > scenario.numAnesthesiologists:
                    stats["anesthesia_penalty"] += 1.0
            else:
                active -= 1

        # ICU bed capacity
        icu_today = sum(1 for s in surgeries if s.requiresICU)
        if icu_today > scenario.icuBeds:
            stats["icu_penalty"] += float(icu_today - scenario.icuBeds)

    total_duration = sum(
        s.duration for s in scheduled
    )
    total_capacity = stats["rooms_used"] * stats[
        "window_minutes"
    ]
    if total_capacity > 0:
        stats["utilization"] = (
            total_duration / total_capacity * 100.0
        )

    if room_loads:
        mean_load = (
            sum(room_loads) / len(room_loads)
        )
        if mean_load > 0:
            variance = sum(
                (load - mean_load) ** 2
                for load in room_loads
            ) / len(room_loads)
            std = math.sqrt(variance)
            stats["fairness"] = max(
                0.0, 1.0 - (std / mean_load)
            )

    return Schedule(surgeries=scheduled), stats


def _date_from_start(start_date, start_minutes: float) -> str:
    day_index = int(start_minutes // (24 * 60))
    date = start_date + timedelta(days=day_index)
    return date.isoformat()


def _eval_genes(
    scenario: Scenario,
    genes: Dict[str, Gene],
) -> Individual:
    schedule, stats = _build_schedule(scenario, genes)

    # Normalise time-based values to per-surgery averages so they sit in the
    # same order-of-magnitude as the count-based penalty terms (~0–300).
    n = max(1, len(schedule.surgeries))
    avg_waiting = stats["waiting_time"] / n
    avg_overtime = stats["overtime"] / n

    fitness = (
        avg_waiting * WEIGHTS["waiting_time"]
        + avg_overtime * WEIGHTS["overtime"]
        + stats["preference_penalty"] * WEIGHTS["preference"]
        + stats["availability_penalty"] * WEIGHTS["availability"]
        + stats["equipment_penalty"] * WEIGHTS["equipment"]
        + stats["surgeon_penalty"] * WEIGHTS["surgeon_conflict"]
        + stats["urgency_penalty"] * WEIGHTS["urgency"]
        + stats["surgeon_hours_penalty"] * WEIGHTS["surgeon_hours"]
        + stats["anesthesia_penalty"] * WEIGHTS["anesthesia"]
        + stats["icu_penalty"] * WEIGHTS["icu"]
        + stats["emergency_slot_penalty"] * WEIGHTS["emergency_slot"]
    )

    metrics = (
        avg_waiting,          # per-surgery average; used by Pareto & comparison
        stats["utilization"],
        stats["fairness"],
    )
    return Individual(genes=genes, fitness=fitness, metrics=metrics)


def _random_individual(
    scenario: Scenario,
    rng: random.Random,
) -> Individual:
    genes = {
        surgery.id: Gene(
            room=rng.randrange(max(1, scenario.numRooms)),
            order_key=rng.random(),
        )
        for surgery in scenario.surgeries
    }
    return _eval_genes(scenario, genes)


def _find_best_room(
    surgery,
    room_loads: Dict[int, float],
    equipment_map: Dict[int, set],
    num_rooms: int,
) -> int:
    """Pick the room with the lowest heuristic cost for a surgery.

    Scoring:
    - 100 pts per missing required equipment item (hard constraint proxy)
    - 50 pts if the room does not match the surgeon's preference
    - current room load in minutes (load-balancing)
    """
    best_room = 0
    best_score = float("inf")
    for room in range(num_rooms):
        score = 0.0
        if surgery.requiredEquipment:
            available = equipment_map.get(room + 1, set())
            missing = [
                item
                for item in surgery.requiredEquipment
                if item not in available
            ]
            score += len(missing) * 100.0
        if surgery.roomPreference and surgery.roomPreference - 1 != room:
            score += 50.0
        score += room_loads.get(room, 0.0)
        if score < best_score:
            best_score = score
            best_room = room
    return best_room


def _heuristic_individual(
    scenario: Scenario,
    rng: random.Random,
) -> Individual:
    """Create an individual using constraint-aware heuristic placement.

    For each day:
    - Surgeries are sorted by urgency (high first), then by duration (shorter first).
    - Each surgery is assigned to the room that best satisfies equipment
      requirements and surgeon preferences while balancing load.
    - The order_key encodes urgency rank with a small random perturbation
      so that different individuals in the population have diversity.
    """
    equipment_map: Dict[int, set] = {
        room.roomId: set(room.equipment)
        for room in scenario.roomEquipment
    }

    surgeries_by_date: Dict[str, list] = {}
    for surgery in scenario.surgeries:
        surgeries_by_date.setdefault(surgery.date, []).append(surgery)

    genes: Dict[str, Gene] = {}

    for _, surgeries in surgeries_by_date.items():
        # High urgency first; within same urgency, shorter surgeries first
        # (better bin-packing, fewer overtime situations)
        sorted_surgeries = sorted(
            surgeries,
            key=lambda s: (-_urgency_score(s.urgency), s.durationMinutes),
        )

        room_loads: Dict[int, float] = {
            r: 0.0 for r in range(scenario.numRooms)
        }

        for order_idx, surgery in enumerate(sorted_surgeries):
            best_room = _find_best_room(
                surgery, room_loads, equipment_map, scenario.numRooms
            )
            # Encode urgency ordering as order_key in [0, 1] with small noise
            urgency_rank = order_idx / max(1, len(sorted_surgeries))
            order_key = urgency_rank + rng.uniform(-0.05, 0.05)
            order_key = max(0.0, min(1.0, order_key))
            genes[surgery.id] = Gene(room=best_room, order_key=order_key)
            room_loads[best_room] += float(surgery.durationMinutes)

    return _eval_genes(scenario, genes)


def _tournament(
    population: List[Individual],
    rng: random.Random,
    size: int = 3,
) -> Individual:
    candidates = rng.sample(
        population, k=min(size, len(population))
    )
    return min(candidates, key=lambda item: item.fitness)


def _crossover(
    a: Individual,
    b: Individual,
    rng: random.Random,
) -> Dict[str, Gene]:
    genes: Dict[str, Gene] = {}
    for key in a.genes.keys():
        if rng.random() < 0.5:
            genes[key] = a.genes[key]
        else:
            genes[key] = b.genes[key]
    return genes


def _mutate(
    genes: Dict[str, Gene],
    scenario: Scenario,
    rng: random.Random,
    rate: float,
) -> None:
    for key, gene in genes.items():
        if rng.random() < rate:
            gene.room = rng.randrange(max(1, scenario.numRooms))
        if rng.random() < rate:
            gene.order_key = rng.random()


def optimize_scenario(
    scenario: Scenario,
    seed: int | None = None,
    init_method: str = "random",
) -> OptimizationResponse:
    _zero_penalties = {
        "waitingTime": 0.0, "avgWaitingTime": 0.0, "overtime": 0.0,
        "roomPreference": 0.0, "roomAvailability": 0.0, "equipment": 0.0,
        "surgeonConflict": 0.0, "urgencyOrdering": 0.0,
        "surgeonHours": 0.0, "anesthesia": 0.0, "icu": 0.0, "emergencySlot": 0.0,
    }
    if not scenario.surgeries:
        return OptimizationResponse(
            pareto=[],
            schedule=Schedule(surgeries=[]),
            stats={
                "population": 0, "generations": 0, "bestFitness": 0.0,
                "avgFitness": 0.0, "worstFitness": 0.0,
                "initMethod": init_method, "initFitness": 0.0,
                "convergence": [], "penalties": _zero_penalties,
            },
        )

    # Use two independent RNGs so the evolutionary randomness (crossover /
    # mutation / tournament) is identical regardless of how many random numbers
    # the initialization step consumed.  This makes the comparison between
    # "random" and "heuristic" init fair: the only variable is initialization.
    if seed is not None:
        init_seed = seed
        # Derive a deterministic but independent seed via a simple hash step
        evo_seed = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFF_FFFF_FFFF_FFFF
    else:
        init_seed = None
        evo_seed = None

    init_rng = random.Random(init_seed)
    evo_rng = random.Random(evo_seed)

    population_size = max(10, scenario.population)
    generations = max(1, scenario.generations)

    if init_method == "heuristic":
        population = [
            _heuristic_individual(scenario, init_rng)
            for _ in range(population_size)
        ]
    else:
        population = [
            _random_individual(scenario, init_rng)
            for _ in range(population_size)
        ]

    # Record gen-0 fitness so callers can see where each method starts
    init_best = min(population, key=lambda item: item.fitness)
    init_fitness = round(init_best.fitness, 4)

    # Track convergence: record best fitness at ~10 evenly-spaced checkpoints
    convergence: list[dict] = [
        {"generation": 0, "bestFitness": init_fitness}
    ]
    checkpoint_interval = max(1, generations // 10)

    for gen in range(1, generations + 1):
        population.sort(key=lambda item: item.fitness)
        elites = population[: max(2, population_size // 10)]
        next_pop = elites[:]

        while len(next_pop) < population_size:
            parent_a = _tournament(population, evo_rng)
            parent_b = _tournament(population, evo_rng)
            child_genes = _crossover(parent_a, parent_b, evo_rng)
            _mutate(child_genes, scenario, evo_rng, rate=0.15)
            next_pop.append(_eval_genes(scenario, child_genes))

        population = next_pop

        if gen % checkpoint_interval == 0 or gen == generations:
            best_now = min(population, key=lambda item: item.fitness)
            convergence.append(
                {"generation": gen, "bestFitness": round(best_now.fitness, 4)}
            )

    best = min(population, key=lambda item: item.fitness)
    best_schedule, best_stats = _build_schedule(scenario, best.genes)

    population.sort(key=lambda item: item.fitness)
    pareto = [
        ParetoPoint(
            waitingTime=item.metrics[0],
            utilization=item.metrics[1],
            fairness=item.metrics[2],
        )
        for item in population[: min(20, len(population))]
    ]

    fitness_values = [item.fitness for item in population]
    stats = {
        "population": population_size,
        "generations": generations,
        "bestFitness": min(fitness_values),
        "avgFitness": sum(fitness_values) / max(1, len(fitness_values)),
        "worstFitness": max(fitness_values),
        "initMethod": init_method,
        "initFitness": init_fitness,
        "convergence": convergence,
        "penalties": {
            "waitingTime": best_stats["waiting_time"],
            "avgWaitingTime": best_stats["waiting_time"] / max(1, len(scenario.surgeries)),
            "overtime": best_stats["overtime"],
            "roomPreference": best_stats["preference_penalty"],
            "roomAvailability": best_stats["availability_penalty"],
            "equipment": best_stats["equipment_penalty"],
            "surgeonConflict": best_stats["surgeon_penalty"],
            "urgencyOrdering": best_stats["urgency_penalty"],
            "surgeonHours": best_stats["surgeon_hours_penalty"],
            "anesthesia": best_stats["anesthesia_penalty"],
            "icu": best_stats["icu_penalty"],
            "emergencySlot": best_stats["emergency_slot_penalty"],
        },
    }

    return OptimizationResponse(
        pareto=pareto, schedule=best_schedule, stats=stats
    )


# ── NSGA-II (pymoo) ─────────────────────────────────────────────────────────


def optimize_scenario_nsga2(
    scenario: Scenario,
    seed: int | None = None,
) -> OptimizationResponse:
    """Run NSGA-II (pymoo) with heuristic initialisation.

    Three objectives are optimised simultaneously — all expressed as
    minimisation problems:
        F0 = avg_waiting_time / window_minutes   (normalised to [0, 1])
        F1 = (100 - utilisation) / 100           (normalised to [0, 1])
        F2 = 1 - fairness                        (already in [0, 1])

    The best individual from the final Pareto front (lowest weighted fitness)
    is returned as the representative schedule.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback as _PymooCallback
    from pymoo.core.problem import Problem as _PymooProblem
    from pymoo.core.sampling import Sampling as _PymooSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize as _pymoo_minimize
    from pymoo.termination import get_termination
    import numpy as np

    _zero_penalties = {
        "waitingTime": 0.0, "avgWaitingTime": 0.0, "overtime": 0.0,
        "roomPreference": 0.0, "roomAvailability": 0.0, "equipment": 0.0,
        "surgeonConflict": 0.0, "urgencyOrdering": 0.0,
        "surgeonHours": 0.0, "anesthesia": 0.0, "icu": 0.0, "emergencySlot": 0.0,
    }
    if not scenario.surgeries:
        return OptimizationResponse(
            pareto=[], schedule=Schedule(surgeries=[]),
            stats={
                "population": 0, "generations": 0, "bestFitness": 0.0,
                "avgFitness": 0.0, "worstFitness": 0.0,
                "initMethod": "nsga2", "initFitness": 0.0,
                "convergence": [], "penalties": _zero_penalties,
            },
        )

    surgery_ids = [s.id for s in scenario.surgeries]
    n_genes = len(surgery_ids)
    n_rooms = max(1, scenario.numRooms)
    population_size = max(10, scenario.population)
    generations = max(1, scenario.generations)

    # Normalise avg_waiting by the operating-window length so all three
    # objectives are on a comparable [0, 1] scale → better crowding distance.
    window_min = max(
        1,
        _parse_time_minutes(scenario.operatingEndTime)
        - _parse_time_minutes(scenario.operatingStartTime),
    )

    def _decode(x: "np.ndarray") -> Dict[str, Gene]:
        return {
            surgery_ids[i]: Gene(
                room=int(x[i]) % n_rooms,
                order_key=float(np.clip(x[n_genes + i], 0.0, 1.0)),
            )
            for i in range(n_genes)
        }

    class _Problem(_PymooProblem):
        def __init__(self) -> None:
            xl = np.zeros(2 * n_genes)
            xu = np.concatenate(
                [np.full(n_genes, float(n_rooms)), np.ones(n_genes)]
            )
            super().__init__(n_var=2 * n_genes, n_obj=3, xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            F = np.empty((len(X), 3))
            for idx, x in enumerate(X):
                ind = _eval_genes(scenario, _decode(x))
                F[idx, 0] = ind.metrics[0] / window_min      # avg_waiting norm.
                F[idx, 1] = (100.0 - ind.metrics[1]) / 100.0 # 1 - utilisation
                F[idx, 2] = 1.0 - ind.metrics[2]             # 1 - fairness
            out["F"] = F

    class _HeuristicSampling(_PymooSampling):
        def _do(self, problem, n_samples, **kwargs):
            s_rng = random.Random(seed)
            X = np.empty((n_samples, 2 * n_genes))
            for i in range(n_samples):
                ind = _heuristic_individual(scenario, s_rng)
                X[i, :n_genes] = [float(ind.genes[sid].room) for sid in surgery_ids]
                X[i, n_genes:] = [ind.genes[sid].order_key for sid in surgery_ids]
            return X

    # Gen-0 fitness for the comparison chart baseline
    init_ind = _heuristic_individual(scenario, random.Random(seed))
    init_fitness = round(init_ind.fitness, 4)

    checkpoint_interval = max(1, generations // 10)

    class _ConvergenceCallback(_PymooCallback):
        def __init__(self) -> None:
            super().__init__()
            self.points: list[dict] = [
                {"generation": 0, "bestFitness": init_fitness}
            ]

        def notify(self, algorithm) -> None:
            gen = algorithm.n_gen
            if gen % checkpoint_interval != 0 and gen != generations:
                return
            opt = algorithm.opt
            if opt is None or len(opt) == 0:
                return
            X = opt.get("X")
            if X is None or len(X) == 0:
                return
            best_w = min(_eval_genes(scenario, _decode(x)).fitness for x in X)
            self.points.append(
                {"generation": gen, "bestFitness": round(best_w, 4)}
            )

    cb = _ConvergenceCallback()

    if seed is not None:
        np.random.seed(seed)

    result = _pymoo_minimize(
        _Problem(),
        NSGA2(
            pop_size=population_size,
            sampling=_HeuristicSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(prob=0.15, eta=20),
            eliminate_duplicates=True,
        ),
        get_termination("n_gen", generations),
        callback=cb,
        verbose=False,
        save_history=False,
    )

    # Pick best individual from final Pareto front by weighted fitness
    best_genes: Dict[str, Gene] = {}
    best_w = float("inf")
    all_fitness: list[float] = []
    for x in result.X:
        genes = _decode(x)
        ind = _eval_genes(scenario, genes)
        all_fitness.append(ind.fitness)
        if ind.fitness < best_w:
            best_w = ind.fitness
            best_genes = genes

    best_schedule, best_stats = _build_schedule(scenario, best_genes)

    pareto = [
        ParetoPoint(
            waitingTime=float(result.F[i, 0] * window_min),  # back to minutes
            utilization=float((1.0 - result.F[i, 1]) * 100.0),
            fairness=float(1.0 - result.F[i, 2]),
        )
        for i in range(min(20, len(result.F)))
    ]

    return OptimizationResponse(
        pareto=pareto,
        schedule=best_schedule,
        stats={
            "population": population_size,
            "generations": generations,
            "bestFitness": min(all_fitness) if all_fitness else 0.0,
            "avgFitness": sum(all_fitness) / max(1, len(all_fitness)),
            "worstFitness": max(all_fitness) if all_fitness else 0.0,
            "initMethod": "nsga2",
            "initFitness": init_fitness,
            "convergence": cb.points,
            "penalties": {
                "waitingTime": best_stats["waiting_time"],
                "avgWaitingTime": best_stats["waiting_time"]
                / max(1, len(scenario.surgeries)),
                "overtime": best_stats["overtime"],
                "roomPreference": best_stats["preference_penalty"],
                "roomAvailability": best_stats["availability_penalty"],
                "equipment": best_stats["equipment_penalty"],
                "surgeonConflict": best_stats["surgeon_penalty"],
                "urgencyOrdering": best_stats["urgency_penalty"],
                "surgeonHours": best_stats["surgeon_hours_penalty"],
                "anesthesia": best_stats["anesthesia_penalty"],
                "icu": best_stats["icu_penalty"],
                "emergencySlot": best_stats["emergency_slot_penalty"],
            },
        },
    )
