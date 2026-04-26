# Data Card — H4 Skill Gap Analysis

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Employees | `src/skill_gap/data.py::generate_employees` | ≥ 2,200 × 41 (id + 40 skills) | Synthetic employee skill profiles |
| Roles | `src/skill_gap/data.py::generate_roles` | 50 × 42 (id + name + 40 skills) | Target role required-skill profiles |

## Fields

### Employees
- `employee_ref` — pseudonymous id (`E00001` …)
- 40 skill columns, integer level 1..5 (Active Listening, Critical Thinking, …)

### Roles
- `role_id` — `R000` … `R049`
- `role_name` — human-readable name
- 40 skill columns, integer required-level 1..5

## Known limitations
- Skill list is *inspired by* O*NET, not a verbatim O*NET 28.1 dump.
- Effort heuristic (`EFFORT_MONTHS_PER_POINT`) is a rough multiplier, not a measured outcome.
- Synthetic employees have a deliberately spiky profile (4-8 strengths + uniform 1-3 baseline) — real distributions are flatter.

## PII
None. `employee_ref` is a synthetic counter.

## Splits
- 80% train · 20% test (employees only); roles are the static lookup, not split.

## Reproducing
```bash
python -m skill_gap.data
# wrote 2,200 employees -> data/processed/employees.parquet
# wrote 50 roles -> data/processed/roles.parquet
```
Deterministic seeds: employees=7, roles=42.

## Licensing
Synthetic data + code: MIT.
O*NET inspiration: public domain (US DoL).
