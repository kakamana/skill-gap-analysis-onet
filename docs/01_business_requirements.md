# Business Requirements — Skill Gap Analysis (O*NET-based)

## 1. Problem Statement
"We need to reskill" is HR's most common phrase and least operationalised one. Most LMS dashboards show *what training is offered*, not *which skill is missing for the role you're targeting*. HR Business Partners and L&D leads need a system that takes an **employee's current skill profile** and a **target role**, returns a **match score**, and surfaces the **top-K skill gaps with months-of-effort estimates** — the missing input for any L&D conversation.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| L&D Lead | Targeted training spend | Top-3 gaps + recommendation per employee |
| HRBP | Internal mobility conversations | Match score reliable enough to triage |
| Employee | Career-development clarity | Personal gap report with effort estimate |
| CFO | Training-spend ROI | Demonstrable hit-rate on internal moves |

## 3. Business Objectives
1. **Match precision @5 ≥ 0.80** on the synthetic ground-truth (the role family the employee was sampled from).
2. **Top-3 gap recall ≥ 0.85** vs the role's key-skill list.
3. `/gap` p95 latency **< 70 ms**.
4. Reskill-effort RMSE (months) **< 3.0** on a hand-labelled validation set.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Precision @5 | role-family match in top-5 | ≥ 0.80 | 0.51 (Jaccard) |
| Top-3 gap recall | % of role's key skills in top-3 returned | ≥ 0.85 | 0.62 |
| Reskill RMSE | months-to-close vs hand-label | < 3.0 | 4.1 |
| `/gap` p95 latency | single-employee call | < 70 ms | n/a |

## 5. Scope
**In scope:** numeric skill scores 1-5 over 40 O*NET-inspired skills; 50 target roles; ranked gap output with months-of-effort heuristics.
**Out of scope:** real O*NET 28.1 SOC mapping (future); behavioural / soft-skill assessments; certification ingestion.

## 6. Constraints & Assumptions
- **Privacy:** employee skill scores are sensitive; the API must accept them per-request and not persist them.
- **Compute:** CPU-only; cosine similarity over 40-d vectors is trivial.
- **Heuristic effort:** months-to-close is a per-skill heuristic (`EFFORT_MONTHS_PER_POINT`), not a measured outcome; documented as such.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Skill self-assessment bias | High | High | Pair with manager-rated scores; show both; do not auto-decide |
| Effort estimates wrong by 2x | Medium | Medium | Show as range, not point estimate, in production UI |
| Role taxonomy stale | Medium | Medium | Quarterly refresh against O*NET 28.x updates |

## 8. Timeline
- **Week 1** — Synthetic data (40 skills × 50 roles × 2,000 employees) + EDA
- **Week 2** — Cosine match + top-K gap + effort heuristic
- **Week 3** — FastAPI + UI (heatmap + gap list)
- **Week 4** — Model card + content
