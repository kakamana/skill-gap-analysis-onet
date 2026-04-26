# Notebook 03 — Modelling

## 1. Cosine match
>>> `from skill_gap.serve import gap`
>>> `gap(employee_skills_dict, "Data Scientist", k=5)`

## 2. Precision @5 / Recall @10
- Use generation-time strengths as ground-truth label; compute against the full role catalogue.

## 3. Reskill effort calibration
- Compare predicted months vs hand-labelled set (TBD).

## 4. Persist
>>> `models.save(bundle, "tfidf_skills.joblib")`
