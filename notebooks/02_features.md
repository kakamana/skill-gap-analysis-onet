# Notebook 02 — Featurization

>>> `from skill_gap.features import build_skill_tfidf`

## 1. Fit TF-IDF over skill names
>>> `vec = build_skill_tfidf().fit(SKILLS)`
>>> Inspect the learned vocabulary.

## 2. Skill-name embedding sanity
- Cosine between "Programming" and "Software" — should be > "Programming" vs "Active Listening."
- This is the upgrade hook for sentence-transformers.
