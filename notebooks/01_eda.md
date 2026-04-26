# Notebook 01 — EDA: Employee + Role profiles

>>> `from skill_gap.data import generate_employees, generate_roles`

## 1. Skill-score distributions
- Histogram per skill (employees) — confirm the 1-3 + 4-5 bimodal shape.
- Heatmap of role required-levels — confirm sparsity.

## 2. Role similarity
- Pairwise cosine similarity between role profiles.
- Identify near-duplicate roles (Data Scientist ↔ ML Engineer).

## 3. Employee strength profile
- Count of skills ≥ 4 per employee — distribution.
