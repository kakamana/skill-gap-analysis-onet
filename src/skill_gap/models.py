"""TF-IDF over skill names + per-role required-profile lookup."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .data import PROCESSED, SKILLS, generate_employees, generate_roles, write_processed
from .features import build_skill_tfidf

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def fit_skill_embedding() -> dict:
    """Fit TF-IDF over the skill-name vocabulary and persist the artefact.

    Returns the vectorizer + the dense skill-name matrix (one row per skill).
    """
    vec = build_skill_tfidf()
    X = vec.fit_transform(SKILLS).toarray()
    return dict(vectorizer=vec, skill_matrix=X, skills=SKILLS)


def _load_corpus() -> tuple[pd.DataFrame, pd.DataFrame]:
    e_path = PROCESSED / "employees.parquet"
    r_path = PROCESSED / "roles.parquet"
    if e_path.exists() and r_path.exists():
        return pd.read_parquet(e_path), pd.read_parquet(r_path)
    employees = generate_employees()
    roles = generate_roles()
    write_processed(employees, roles)
    return employees, roles


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def train_all() -> dict:
    employees, roles = _load_corpus()
    bundle = fit_skill_embedding()
    save(bundle, "tfidf_skills.joblib")
    return dict(
        n_employees=len(employees),
        n_roles=len(roles),
        n_skills=len(SKILLS),
        skill_matrix_shape=tuple(bundle["skill_matrix"].shape),
    )


if __name__ == "__main__":
    summary = train_all()
    print(summary)
