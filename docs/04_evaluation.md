# Evaluation Plan — Skill Gap Analysis

## 1. Held-out test set
20% of synthetic employees held out; ground-truth role family known from generation.

## 2. Primary scorecard
| Method | Precision @5 | Top-3 gap recall | Reskill RMSE (mo) |
|--------|--------------|------------------|-------------------|
| Jaccard baseline | – | – | – |
| Cosine (raw skill scores) | – | – | – |
| Cosine + skill-name TF-IDF reweight (stretch) | – | – | – |

## 3. Confusion-matrix slices
- Per role family (top-5 most-common families).
- Per "employee strength count" (4 strengths vs 8 strengths — does the matcher hold up at both extremes?)

## 4. Latency
- `/gap` — p95 < 70 ms on 50 concurrent calls.

## 5. Robustness
- Inject ±1 noise into employee scores → measure precision @5 decay.
- Drop one skill from the role profile → measure top-3 gap recall delta.

## 6. Business impact
- Pilot 50 internal-mobility conversations with the dashboard vs without; track interview-pass-rate delta.

## 7. Deployment readiness checklist
- [ ] Precision @5 ≥ 0.80
- [ ] Top-3 gap recall ≥ 0.85
- [ ] Reskill RMSE < 3.0 months (after manual-label calibration)
- [ ] Disclaimer surfaced in every API response and UI screen
- [ ] Model card published at `mlops/model_card.md`
