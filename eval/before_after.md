| Metric | Before | After |
|---|---|---|
| Questions accepted | 20/24 (83%) | 18/24 (75%) |
| Accepted on the first attempt | 8/24 (33%) | 4/24 (17%) |
| Model replies: JSON parsed | 98% (44/45) | 95% (79/83) |
| Model replies: JSON + schema valid | 71% (32/45) | 86% (71/83) |
| Rejections (json / format / grounding / correctness / difficulty) | 1 / 12 / 2 / 10 / not checked | 4 / 8 / 10 / 38 / 8 |
| Accepted questions whose wording matches the level | not checked | 15/18 (easy / medium / hard: 6/7 / 5/6 / 4/5) |
| Mean grounding of accepted questions | 0.88 | 0.91 |
| Difficulty agreement (judge vs requested) | 35% of accepted (no gate) | LLM judge: 39% of accepted (judge scored 33% on labelled questions); wording check: 65% of candidates before the gate |
| Difficulty agreement by level (easy / medium / hard) | 7/8 / 0/6 / 0/6 | LLM judge 7/7 / 0/6 / 0/5; wording 6/7 / 5/10 / 4/6 |
| Explanations with at least one citation | 11/12 | 12/12 |
| Citation validity (cited ids that were retrieved) | 100% | 100% |
| Sentences supported by the chunk they cite | not measured | 0 unsupported shown; 24 of 90 generated sentences removed; 82% of shown sentences cited |
| Explanation words easy / medium / hard | 194 / 198 / 215 | 90 / 119 / 155 |
| Explanations following the level format | not checked | 5/12 (status: {'accepted': 5, 'fallback': 3, 'grounded_only': 4}) |
| Feedback contradicting the grade | not measured (1 seen in the app walkthrough) | 0/36 shown; LLM text replaced 3 times |
| Within-topic jumps over one level (simulated learners) | 10 | 0 |
| Easy -> hard after one right answer (simulated learners) | 10 | 0 |
| Agent: valid LLM choices | 12/12 | 13/13 |
| Agent: actions used with the real model | 4 of 8 | 4 of 8 |
| Agent: reasons contradicting the state | not checked (1 seen in the walkthrough) | 1 detected and replaced |
| End-to-end scenarios | 6/6 | 6/7 |
| Seconds per question | 11.6 | 16.5 |
