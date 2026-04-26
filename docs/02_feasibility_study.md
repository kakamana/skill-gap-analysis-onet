# Feasibility Study — Skill Gap Analysis

## 1. Data feasibility
- **Primary:** synthetic profiles produced by `src/skill_gap/data.py`:
  - `employees.parquet` — ≥ 2,200 employee rows × 40 skill columns
  - `roles.parquet` — 50 target role rows × 40 required-skill columns
- **Skill list:** 40 O*NET-inspired categories (Active Listening, Critical Thinking, Programming, Statistics, …). Verbatim O*NET 28.1 join is left to the production extension.
- **Real-world drop-in:** any HRIS that exports per-employee skill scores 1–5 plus a target-role library can use the same schema.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Match: cosine similarity on 40-d vectors (main); Euclidean L2 (baseline); sentence-transformers on skill names (stretch).
  - Gap: simple difference; weighted by skill-importance category (stretch).
- **Compute:** trivially CPU-bound; one match call < 1 ms.
- **Serving:** FastAPI + a tiny TF-IDF artefact (~300 KB).

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container | ~$8 |
| Storage | ~$1 |
| MLflow (self-hosted) | $0 |
| **Total** | **~$9 / mo** |

**Value:** every L&D dollar that targets a *real* gap instead of a generic catalogue saves both budget and employee time.

## 4. Operational feasibility
- **Retraining:** the role library is the moving part — refresh quarterly. The cosine math is parameter-free.
- **Monitoring:** match-score distribution drift; alert if median match drops > 10 pts.
- **Human-in-the-loop:** every gap report must be reviewed in a 1:1 before any L&D plan is committed.

## 5. Ethical / legal feasibility
- **Confidentiality:** per-request only; nothing persisted server-side.
- **No automated decisions:** the disclaimer in every API response makes this explicit.
- **Bias:** the 1-5 scale is uniform, but cultural / language differences in self-assessment exist; pair with manager-rated scores.

## 6. Recommendation
**Go.** The cosine-similarity approach is honest about what it is (a fast structural baseline). The upgrade path to sentence-transformers + real O*NET SOC mapping is documented and clean.
