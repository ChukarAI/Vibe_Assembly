# INCIDENTS

Recorded failures: symptom, root cause, verified fix, and the
regression guard that keeps each from returning. Newest first.
Searched by the prior-art gate before implementing or debugging.

### 2026-12-25 - clippy-too-many-arguments-up-next-action
- **Symptom:** CI clippy red on every job from wave 336 while local suite passed
- **Root cause:** up_next_action took an eighth verdict argument past the clippy limit
- **Verified fix:** documented allow on up_next_action in wave 338; clippy clean locally and in CI command
- **Regression guard:** cargo clippy --workspace --all-targets -D warnings in CI and wave verification

### 2026-12-25 - orient-stopword-seeding
- **Symptom:** orient how does routing work seeded on work symbols instead of routing
- **Root cause:** query matching seeded on every query word with graph-rank padding to the budget
- **Verified fix:** stopword filter, match_strength idf, confidence widening; corpus precision 9/36 to 9/10
- **Regression guard:** orient_matcher_fixture_corpus_precision_recall pins counts exactly

