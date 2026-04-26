"""Inference helpers: cosine match + ranked gaps + reskill-effort estimate."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .data import PROCESSED, SKILLS, generate_employees, generate_roles, write_processed

# Skill-family rough effort multiplier (months per gap-point)
EFFORT_MONTHS_PER_POINT = {
    "Programming": 1.5, "SQL": 0.8, "Statistics": 1.2, "Machine Learning": 2.0,
    "Data Visualization": 0.6, "Mathematics": 1.5, "Science": 1.5,
    "Negotiation": 1.0, "Persuasion": 1.0, "Active Listening": 0.5, "Speaking": 0.6,
    "Writing": 0.7, "Reading Comprehension": 0.4, "Project Management": 1.0,
    "Critical Thinking": 1.0, "Risk Assessment": 0.9, "Quality Control Analysis": 0.7,
}
DEFAULT_EFFORT = 0.8


@lru_cache(maxsize=1)
def _roles() -> pd.DataFrame:
    parquet = PROCESSED / "roles.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    employees = generate_employees()
    roles = generate_roles()
    write_processed(employees, roles)
    return roles


def _role_row(target_role: str) -> pd.Series:
    roles = _roles()
    sub = roles[(roles["role_name"] == target_role) | (roles["role_id"] == target_role)]
    if sub.empty:
        raise ValueError(f"unknown role: {target_role}")
    return sub.iloc[0]


def _vectorize(skills_dict: dict[str, int]) -> np.ndarray:
    return np.array([skills_dict.get(s, 0) for s in SKILLS], dtype=float)


def gap(employee_skills: dict[str, int], target_role: str, k: int = 5) -> dict:
    role = _role_row(target_role)
    role_vec = np.array([role[s] for s in SKILLS], dtype=float)
    emp_vec = _vectorize(employee_skills)

    score = float(cosine_similarity(emp_vec.reshape(1, -1), role_vec.reshape(1, -1))[0, 0])

    gaps = []
    for s in SKILLS:
        gap_pts = max(0.0, float(role[s]) - float(emp_vec[SKILLS.index(s)]))
        if gap_pts > 0 and float(role[s]) >= 3:  # only flag "important" skills
            months = round(gap_pts * EFFORT_MONTHS_PER_POINT.get(s, DEFAULT_EFFORT), 1)
            gaps.append(
                dict(
                    skill=s,
                    required=float(role[s]),
                    employee=float(emp_vec[SKILLS.index(s)]),
                    gap=gap_pts,
                    months_to_close=months,
                    recommendation=_recommend(s, gap_pts),
                )
            )
    gaps.sort(key=lambda x: -x["gap"])
    top_gaps = gaps[:k]
    total_months = float(sum(g["months_to_close"] for g in top_gaps))
    return dict(
        match_score=score,
        target_role=str(role["role_name"]),
        top_gaps=top_gaps,
        reskill_effort_months=total_months,
    )


def _recommend(skill: str, gap_pts: float) -> str:
    if gap_pts >= 3:
        return f"Multi-quarter intensive on {skill}: bootcamp + on-the-job project"
    if gap_pts >= 2:
        return f"Targeted course + mentor pairing on {skill}"
    return f"Self-paced module on {skill} with weekly checkpoints"
