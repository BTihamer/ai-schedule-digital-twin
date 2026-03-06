from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SurgeryInput(BaseModel):
    id: str
    date: str
    durationMinutes: int
    urgency: Literal["low", "medium", "high"]
    roomPreference: Optional[int] = None
    notes: Optional[str] = None
    surgeonName: str
    specialty: str
    estimatedStaff: int
    requiredEquipment: List[str] = Field(default_factory=list)
    patientPriorityScore: Optional[int] = None
    requiresICU: bool = False
    waitingSinceDays: Optional[int] = None


class RoomAvailability(BaseModel):
    id: str
    date: str
    roomsAvailable: int


class RoomEquipment(BaseModel):
    roomId: int
    equipment: List[str] = Field(default_factory=list)


class Scenario(BaseModel):
    numRooms: int
    numDays: int
    startDate: str
    operatingStartTime: str
    operatingEndTime: str
    urgencyRate: float
    population: int
    generations: int
    surgeries: List[SurgeryInput] = Field(default_factory=list)
    roomAvailability: List[RoomAvailability] = Field(
        default_factory=list
    )
    masterEquipment: List[str] = Field(default_factory=list)
    roomEquipment: List[RoomEquipment] = Field(default_factory=list)
    initMethod: Optional[str] = "random"
    turnaroundMinutes: int = 15
    surgeonMaxDailyMinutes: int = 480
    numAnesthesiologists: int = 2
    icuBeds: int = 4
    reserveEmergencySlot: bool = True


class StoredScenario(BaseModel):
    scenarioId: str
    receivedAt: str
    scenario: Scenario


class ParetoPoint(BaseModel):
    waitingTime: float
    utilization: float
    fairness: float


class ScheduledSurgery(BaseModel):
    id: str
    room: int
    start: float
    duration: float
    surgeonName: str


class Schedule(BaseModel):
    surgeries: List[ScheduledSurgery]


class PenaltyStats(BaseModel):
    waitingTime: float
    avgWaitingTime: float
    overtime: float
    roomPreference: float
    roomAvailability: float
    equipment: float
    surgeonConflict: float
    urgencyOrdering: float
    surgeonHours: float
    anesthesia: float
    icu: float
    emergencySlot: float


class ConvergencePoint(BaseModel):
    generation: int
    bestFitness: float


class OptStats(BaseModel):
    population: int
    generations: int
    bestFitness: float
    avgFitness: float
    worstFitness: float
    initMethod: str
    initFitness: float
    convergence: List[ConvergencePoint]
    penalties: PenaltyStats


class OptimizationResponse(BaseModel):
    pareto: List[ParetoPoint]
    schedule: Schedule
    stats: OptStats


class ComparisonResponse(BaseModel):
    random: OptimizationResponse
    heuristic: OptimizationResponse
    nsga2: OptimizationResponse
