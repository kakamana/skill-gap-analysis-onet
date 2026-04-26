"""Smoke tests for the skill-gap project."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_roles_list():
    r = client.get("/roles")
    assert r.status_code == 200
    assert "Data Scientist" in r.json()["roles"]


def test_gap_smoke():
    from skill_gap.data import SKILLS

    skills = {s: 2 for s in SKILLS}
    for s in ["SQL", "Statistics", "Critical Thinking", "Programming", "Machine Learning"]:
        skills[s] = 5
    r = client.post(
        "/gap",
        json={"employee_skills": skills, "target_role": "Data Scientist", "k": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["match_score"] <= 1.0
    assert isinstance(body["top_gaps"], list)
    assert body["target_role"] == "Data Scientist"


def test_data_generator_shape():
    from skill_gap.data import SKILLS, generate_employees, generate_roles

    e = generate_employees(n_rows=100, seed=1)
    r = generate_roles(seed=1)
    assert len(e) == 100
    assert len(r) == 50
    for s in SKILLS:
        assert s in e.columns
        assert s in r.columns
