"""FastAPI for Skill Gap Analysis.

Endpoints:
    GET  /health
    GET  /roles                     - list of available target roles
    POST /gap                       - employee_skills + target_role → match + gaps
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Skill Gap Analysis - HR", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Skill gaps are an L&D conversation starter, not a basis for individual evaluation. "
    "Months-of-effort estimates are heuristic, not contractual."
)


class GapRequest(BaseModel):
    employee_skills: dict[str, int] = Field(
        description="Skill name -> level 1..5",
    )
    target_role: str
    k: int = 5


class GapItem(BaseModel):
    skill: str
    required: float
    employee: float
    gap: float
    months_to_close: float
    recommendation: str


class GapResponse(BaseModel):
    match_score: float
    target_role: str
    top_gaps: list[GapItem]
    reskill_effort_months: float
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/roles")
def roles() -> dict:
    try:
        from skill_gap.serve import _roles  # noqa: PLC0415

        df = _roles()
        return {"roles": df["role_name"].tolist()}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/gap", response_model=GapResponse)
def gap(req: GapRequest) -> GapResponse:
    try:
        from skill_gap.serve import gap as do_gap

        result = do_gap(req.employee_skills, req.target_role, k=req.k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return GapResponse(**result)
