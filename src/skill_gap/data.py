"""Synthetic O*NET-inspired employee + role skill datasets.

Outputs:
    data/processed/employees.parquet  — ≥ 2,000 employees × 40 skill scores (1..5)
    data/processed/roles.parquet      — 50 target roles × 40 required skill levels (1..5)

The skill list is inspired by O*NET work-content categories (Active Listening,
Critical Thinking, Programming, etc.) but is *not* a verbatim O*NET dump.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

SKILLS = [
    "Active Listening", "Critical Thinking", "Reading Comprehension", "Writing",
    "Speaking", "Mathematics", "Science", "Programming", "SQL", "Statistics",
    "Data Visualization", "Machine Learning", "Project Management", "Negotiation",
    "Persuasion", "Service Orientation", "Coordination", "Time Management",
    "Operations Analysis", "Systems Analysis", "Quality Control Analysis",
    "Equipment Maintenance", "Equipment Selection", "Installation", "Repairing",
    "Troubleshooting", "Complex Problem Solving", "Judgment & Decision Making",
    "Active Learning", "Learning Strategies", "Monitoring", "Social Perceptiveness",
    "Instructing", "Management of Personnel Resources", "Management of Financial Resources",
    "Management of Material Resources", "Technology Design", "Operations Monitoring",
    "Process Engineering", "Risk Assessment",
]
assert len(SKILLS) == 40

ROLE_FAMILIES = {
    "Data Scientist":         ["Programming", "SQL", "Statistics", "Machine Learning", "Critical Thinking", "Data Visualization"],
    "Data Engineer":          ["Programming", "SQL", "Systems Analysis", "Operations Analysis", "Time Management"],
    "ML Engineer":            ["Programming", "Machine Learning", "Systems Analysis", "Complex Problem Solving"],
    "Software Engineer":      ["Programming", "Systems Analysis", "Critical Thinking", "Time Management"],
    "Product Manager":        ["Negotiation", "Persuasion", "Project Management", "Speaking", "Writing"],
    "Project Manager":        ["Project Management", "Coordination", "Time Management", "Negotiation"],
    "BI Analyst":             ["SQL", "Data Visualization", "Statistics", "Critical Thinking"],
    "HR Business Partner":    ["Active Listening", "Negotiation", "Social Perceptiveness", "Speaking"],
    "L&D Specialist":         ["Instructing", "Learning Strategies", "Active Learning", "Speaking"],
    "Talent Acquisition":     ["Active Listening", "Persuasion", "Speaking", "Service Orientation"],
    "UX Researcher":          ["Active Listening", "Writing", "Critical Thinking", "Social Perceptiveness"],
    "Designer":               ["Technology Design", "Writing", "Active Listening"],
    "Marketing Manager":      ["Persuasion", "Writing", "Project Management", "Speaking"],
    "Content Strategist":     ["Writing", "Reading Comprehension", "Critical Thinking"],
    "Sales Executive":        ["Persuasion", "Negotiation", "Speaking", "Service Orientation"],
    "Account Manager":        ["Service Orientation", "Negotiation", "Coordination", "Active Listening"],
    "Customer Success":       ["Service Orientation", "Active Listening", "Speaking"],
    "Operations Manager":     ["Operations Analysis", "Project Management", "Coordination", "Time Management"],
    "Supply Chain Analyst":   ["Operations Analysis", "Mathematics", "Critical Thinking", "SQL"],
    "Finance Analyst":        ["Mathematics", "Statistics", "Critical Thinking", "Writing"],
    "Accountant":             ["Mathematics", "Quality Control Analysis", "Time Management"],
    "Auditor":                ["Quality Control Analysis", "Critical Thinking", "Reading Comprehension"],
    "Compliance Officer":     ["Reading Comprehension", "Critical Thinking", "Risk Assessment"],
    "Risk Analyst":           ["Risk Assessment", "Statistics", "Critical Thinking"],
    "Internal Comms":         ["Writing", "Speaking", "Active Listening"],
    "Recruiter":              ["Active Listening", "Persuasion", "Speaking"],
    "Field Engineer":         ["Troubleshooting", "Repairing", "Equipment Maintenance", "Installation"],
    "Maintenance Tech":       ["Equipment Maintenance", "Repairing", "Operations Monitoring"],
    "Manufacturing Lead":     ["Process Engineering", "Operations Monitoring", "Quality Control Analysis"],
    "QA Engineer":            ["Quality Control Analysis", "Critical Thinking", "Programming"],
    "Site Reliability Eng":   ["Troubleshooting", "Programming", "Systems Analysis"],
    "Network Engineer":       ["Systems Analysis", "Troubleshooting", "Installation"],
    "Cybersecurity Analyst":  ["Risk Assessment", "Systems Analysis", "Programming"],
    "Data Analyst":           ["SQL", "Statistics", "Data Visualization", "Critical Thinking"],
    "Research Scientist":     ["Science", "Statistics", "Critical Thinking", "Writing"],
    "Lab Technician":         ["Science", "Quality Control Analysis", "Equipment Selection"],
    "Healthcare Specialist":  ["Active Listening", "Service Orientation", "Social Perceptiveness"],
    "Public Health Analyst":  ["Statistics", "Writing", "Critical Thinking"],
    "Teacher":                ["Instructing", "Active Listening", "Learning Strategies"],
    "Curriculum Designer":    ["Learning Strategies", "Writing", "Active Learning"],
    "Operations Analyst":     ["Operations Analysis", "Mathematics", "Statistics"],
    "Procurement Specialist": ["Negotiation", "Management of Material Resources", "Coordination"],
    "Logistics Coordinator":  ["Coordination", "Operations Monitoring", "Time Management"],
    "Construction Foreman":   ["Coordination", "Management of Personnel Resources", "Quality Control Analysis"],
    "Hospitality Manager":    ["Service Orientation", "Coordination", "Speaking"],
    "Retail Manager":         ["Service Orientation", "Coordination", "Management of Personnel Resources"],
    "Public Sector Officer":  ["Reading Comprehension", "Writing", "Judgment & Decision Making"],
    "Policy Analyst":         ["Writing", "Critical Thinking", "Reading Comprehension"],
    "Strategy Consultant":    ["Critical Thinking", "Writing", "Speaking", "Negotiation"],
    "Executive Assistant":    ["Coordination", "Time Management", "Service Orientation"],
}
assert len(ROLE_FAMILIES) == 50


def _role_required_profile(rng: np.random.Generator, key_skills: list[str]) -> dict[str, int]:
    """A role profile: key skills score 4-5, related skills 2-3, others 1."""
    profile = {s: 1 for s in SKILLS}
    for s in key_skills:
        profile[s] = int(rng.integers(4, 6))  # 4 or 5
    # Sprinkle a few related-but-not-required at level 2-3
    related = rng.choice(SKILLS, size=4, replace=False)
    for s in related:
        if profile[s] == 1:
            profile[s] = int(rng.integers(2, 4))
    return profile


def generate_roles(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for role_id, (role, key_skills) in enumerate(ROLE_FAMILIES.items()):
        profile = _role_required_profile(rng, key_skills)
        rows.append({"role_id": f"R{role_id:03d}", "role_name": role, **profile})
    return pd.DataFrame(rows)


def _employee_profile(rng: np.random.Generator) -> dict[str, int]:
    """Each employee has 4–8 strengths and the rest are uniformly random 1–3."""
    profile = {s: int(rng.integers(1, 4)) for s in SKILLS}
    n_strengths = int(rng.integers(4, 9))
    strengths = rng.choice(SKILLS, size=n_strengths, replace=False)
    for s in strengths:
        profile[s] = int(rng.integers(4, 6))
    return profile


def generate_employees(n_rows: int = 2200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        profile = _employee_profile(rng)
        rows.append({"employee_ref": f"E{i:05d}", **profile})
    return pd.DataFrame(rows)


def write_processed(employees: pd.DataFrame, roles: pd.DataFrame) -> tuple[Path, Path]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    e_out = PROCESSED / "employees.parquet"
    r_out = PROCESSED / "roles.parquet"
    employees.to_parquet(e_out, index=False)
    roles.to_parquet(r_out, index=False)
    return e_out, r_out


if __name__ == "__main__":
    employees = generate_employees()
    roles = generate_roles()
    e_out, r_out = write_processed(employees, roles)
    print(f"wrote {len(employees):,} employees -> {e_out}")
    print(f"wrote {len(roles):,} roles -> {r_out}")
