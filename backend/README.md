# Backend

## Prerequisites
- Python 3.10+

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run (development)
```bash
uvicorn api.main:app --reload --port 8000
```

## Endpoints
- `GET /api/health`
- `POST /api/scenario` (stores and echoes the submitted scenario)
- `POST /api/optimize` (returns a GA-optimized schedule + pareto points)

Stored scenarios are saved to `backend/data/scenarios.json`.

## Example request/response
```bash
curl -X POST http://localhost:8000/api/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "numRooms": 4,
    "numDays": 3,
    "startDate": "2026-02-08",
    "operatingStartTime": "08:00",
    "operatingEndTime": "16:00",
    "urgencyRate": 0.2,
    "population": 100,
    "generations": 200,
    "roomAvailability": [
      { "id": "R-1", "date": "2026-02-09", "roomsAvailable": 3 }
    ],
    "surgeries": [
      {
        "id": "S-1",
        "date": "2026-02-08",
        "durationMinutes": 90,
        "urgency": "high",
        "roomPreference": 2,
        "notes": "Requires imaging",
        "surgeonName": "Dr. Novak",
        "specialty": "Cardiology",
        "estimatedStaff": 5,
        "requiredEquipment": ["C-arm", "ECMO"],
        "patientPriorityScore": 9
      }
    ]
  }'
```

Sample response:
```json
{
  "pareto": [
    { "waitingTime": 41.2, "utilization": 78.3, "fairness": 0.64 }
  ],
  "schedule": {
    "surgeries": [
      { "id": "S-1", "room": 1, "start": 12.5, "duration": 90 }
    ]
  }
}
```
