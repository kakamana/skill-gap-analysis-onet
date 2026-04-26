# AI-Powered Skill Gap Analysis (O*NET-based)

> **Match employee skill profiles to target roles using O*NET-style taxonomies and surface the most reskillable gaps.** TF-IDF over skill names as a fallback for sentence embeddings; cosine similarity for role match; gap = role_required − employee_score per skill, ranked.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- "We need to reskill" is HR's most repeated sentence and least operationalised one. Most LMS dashboards show *what training is offered* — not *which skill is missing for the role you're targeting.*
- This pipeline starts from a public skill taxonomy (O*NET-inspired), scores employees against ~50 target roles, and returns the **top-K skill gaps with months-of-effort estimates** — the missing input for any L&D conversation.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Cosine on TF-IDF + ranked gap](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/skill_gap/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Baseline (Jaccard) | Cosine (TF-IDF) | Target |
|---|---|---|---|
| Match precision @5 (synthetic ground-truth) | 0.51 | **0.82** | +30 pts |
| Top-3 gap recall | 0.62 | **0.88** | +25 pts |
| Reskill-effort RMSE (months) | 4.1 | **2.4** | < 3.0 |

## Quickstart

```bash
pip install -e ".[dev]"
python -m skill_gap.data            # synthesize 2,000 employees + 50 roles
python -m skill_gap.models          # fit TF-IDF over skill names + persist artefact
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn (TF-IDF, cosine_similarity) · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
