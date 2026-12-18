# Change tracker — quality-improvement phase (17 Dec 2026)

A plain log of every problem found after the first full run, why it happened, what was changed, in which files,
how it was tested, and the result. Written like a `git log`: newest phase at the bottom.
Numbers come from saved result files only (baseline: `eval/baseline_v1/`, after: `eval/` and `eval/before_after.md`).

## 0. Safety first
| What | Where |
|---|---|
| Full copy of the working project before any change | `~/Desktop/NLP_Project6_Main_backup_v1_2026-12-17/` (moved 18 Dec to `~/Desktop/NLP_Project6_Archive/01_V1_first_version_17Dec/`) |
| Zip of the working project | `~/Desktop/NLP_Project6_Main_v1.zip` (moved 18 Dec to `~/Desktop/NLP_Project6_Archive/01_V1_first_version_17Dec/`) |
| Baseline results (inside the project, read by `scripts/compare_baseline.py`) | `eval/baseline_v1/` (`partB`, `partC`, `agent`). The V1 executed notebook and V1 rubric sheet moved 18 Dec to `~/Desktop/NLP_Project6_Archive/01_V1_first_version_17Dec/` |
| History (V1, dev runs, tracker, screenshots, audit, course documents, superseded packages) | `~/Desktop/NLP_Project6_Archive/` (outside the submission; see its README) |
| Part A | **not changed** — checked file by file with `cmp` against Role A's bundle (section 10) |

## 1. FIX-01 — difficulty progression
- **Problem.** One right answer moved a learner from *easy* straight to *hard* (seen in the app walkthrough and in
  the simulated learners: 10 easy→hard jumps).
- **Root cause.** Level was chosen from mastery alone: after one answer, mastery = 1/1 = 100% ≥ 0.75 → hard.
- **Change.** `learner/profile.py` now replays the topic's answers: start at easy; **up one level** after 2 right in a
  row *and* mastery ≥ 0.6; **down one level** after 2 wrong in a row; **mastered** after 2 right in a row at hard and
  mastery ≥ 0.75. Re-explain after 2 wrong in a row or a wrong answer at easy. Last-5 mastery kept.
  Settings in `bc_config.py` (`WINDOW`, `STEP_STREAK`, `PROMOTE_MIN_MASTERY`, `MASTERED_FROM`).
- **Why it works.** Two lucky guesses in a row on 4 options happen ~6% of the time (vs 25% for one); the level can
  only change by one step per decision, so a jump is impossible by construction.
- **Tests.** `tests/test_core.py`: one right answer does not jump; climbs one step at a time; 2 wrong → one level down
  + re-explain; repeated wrong stays easy; improving learner; **all 256 answer sequences of length 8** never skip a
  level and never reach hard in the first 4 answers. Simulated learners: within-topic jumps 10 → 0.

## 2. FIX-04 — feedback that contradicted the grade
- **Problem.** After a wrong answer the feedback said "mostly correct… keep up the good work".
- **Root cause.** One feedback prompt for both cases; the model was given the grade but a small model ignored it.
- **Change.** `generation/generator.py::grade_answer` — grading stays deterministic (`choice == correct_index`).
  Separate prompts `feedback_correct.txt` / `feedback_wrong.txt` (the wrong one forbids praise and asks: what the
  mistake was, why the right answer is right). A word check (`validation.feedback_contradicts`) rejects praise after a
  wrong answer or blame after a right one; then a fixed template is used. The message always starts with
  "✅ Correct!" or "❌ Not quite — the right answer is: …", so the grade is never hidden. `feedback_source` records
  `llm` or `template`.
- **Tests.** unit tests with a fake model that praises a wrong answer → template used; eval: every accepted question
  answered once right and once wrong (`eval/partB/feedback_eval.csv`); e2e scenario 6.

## 3. FIX-02 / FIX-06 — question difficulty and reliability
- **Problem.** Judge agreed with the requested level only 35% (medium 0/6, hard 0/6); only 33% of questions were
  accepted on the first try; 12 of 45 replies broke the JSON schema.
- **Root cause.** One generic prompt with a one-line difficulty definition; the 1.5B model writes recall questions by
  default; the JSON had to be invented from a description.
- **Change.** `question.txt` + `question_easy/medium/hard.txt` (reasoning pattern + example per level), a filled-in
  JSON shape with the real chunk ids, and the answer is started for the model (`{"question": "` prefill).
  `difficulty_judge.txt` rewritten with definitions and an example per level. `validation.validate` now also checks
  difficulty (rejects a mismatch → retry). **Superseded later (section 7):** the gate became the keyword wording rule
  (the LLM judge scored 33 % on labelled questions and is only logged), retries became 4, the copyable examples
  were removed from the prompts, and a wording-only failure may be served marked `difficulty_confirmed: False`. Pydantic schema, grounding and blind solve unchanged.
  The evaluation measures difficulty agreement on **all candidates before the gate** (honest number) and checks the
  judge on 12 author-labelled questions (`eval/dev/judge_calibration.csv`, development data, not human evaluation).
- **Metric fix.** The old "JSON valid 73%" counted only schema errors and missed 1 unparseable reply; now two numbers
  are reported (JSON parsed / JSON + schema valid), recomputed the same way for the baseline.

## 4. FIX-03 / FIX-05 — explanations by level, and grounding
- **Problem.** Easy/medium/hard explanations were all ~200 words and looked alike; one explanation cited nothing; a
  re-explanation invented an x/y-axis graph not in the slides.
- **Change.** Level guides `explanation_easy/medium/hard.txt` (easy: short + everyday example; medium: key terms + NLP
  example; hard: comparison + limitation), word limits and token budgets per level. **Superseded later (section 7):** the model no longer writes citations;
  the program attributes each sentence to its best-overlapping chunk and removes unsupported sentences.
  `explain_validated()` checks: citations exist, cited ids were retrieved, each cited sentence's words appear in its
  chunk (≥30%), format lines present, length. Up to 3 tries; the last retrieves 2× chunks; if no try is grounded, the
  lecture text itself is shown (`fallback`) — never an unchecked answer. The app shows only the cited sources.
- **Limits (stated everywhere).** Word overlap and valid ids do not prove a sentence is true; human faithfulness
  checking stays separate.

## 5. FIX-07 — agent
- **Problem.** The agent's reason said "answered correctly once" after a wrong answer; ASK_HARDER could bypass the
  profile; only 4 of 8 actions were ever used with the real model.
- **Change.** `agent/tutor_agent.py`: the state is given as plain sentences; ASK_HARDER only allowed when one more
  right answer would raise the level anyway; ASK_EASIER only after a wrong answer above easy; a reason that
  contradicts the state is replaced by the rule's reason (counted as `reasons_replaced`); RETRIEVE_MORE uses
  2× chunks with the checked explanation. Mechanism C unchanged. `eval_agent.py` reports which actions were used with
  the real model and which are covered **only by unit tests** (`tests/test_agent_rules.py` executes every action).

## 6. FIX-08 — documentation
README, notebook, report and study guide updated: human evaluation **pending**, citation validity ≠ coverage,
BM25 active (dense embeddings evaluated by Role A but not used), JSON reliability described with both numbers,
"ran without error" ≠ "content correct", before/after table generated from files (`scripts/compare_baseline.py`).

## 7. Problems met while doing the work (and how they were solved)
| Problem | Fix |
|---|---|
| AppTest picked the sidebar radio instead of the answer radio | select radios by label |
| Streamlit behind Colab's proxy: websocket failed | `--server.enableCORS false --server.enableXsrfProtection false` |
| A comment swallowed the end of a `subprocess` line in the Colab cell | rewrote the line |
| Project folder moved mid-work to `~/Desktop/untitled folder/` | re-applied the last patch at the new path |
| Test fixture missing `source` / `page` | added fields |
| Simulator "jumps" counted topic changes (hard on topic 1 → easy on topic 2) | count only within one topic |
| Deletion commands blocked by the safety hook | used the Trash (`safe-delete`) / avoided deletes |
| Dev run 1: model invented examples → grounding rejections; explanations never cited | the **program** now adds citations (`attribute()`): each sentence cites the retrieved chunk it overlaps most (≥ 0.3), unsupported sentences are removed |
| Dev run 2: the LLM difficulty judge agreed with author labels only 33% (medium 0/4, hard 0/4) | the judge is **logged only**; a simple wording rule (`structure_level`) is the gate. It is weak evidence too, see the report |
| Dev run 3: "use single quotes" instruction → single-quoted keys, missing final `}` | instruction removed; `parse_json()` repairs only those two cases and counts every repair |
| Dev run 3: feedback said "partially correct" on a wrong answer | added to the praise list → deterministic fallback |
| Acceptance too low on dev runs | `MAX_RETRIES` 2 → 4 (**so total acceptance is not directly comparable with v1; first-try acceptance is**) |
| Final attempt 1 crashed: `Single '}' encountered in format string` (my own `}` in question.txt) | escaped as `}}`; new test formats every real prompt template |
| Final attempt 2 stopped at section 9: no valid medium question for *Text classification* after 5 attempts (wrong number of options, wording looked easy) | (a) a question that passed format + grounding + blind solve but failed **only** the wording check may be served, marked `difficulty_confirmed: False` (shown in the app). Invalid questions are still never served. (b) demo cells and every evaluation cell catch errors and print them, and results are zipped after each evaluation, so one failure cannot lose the run. (c) the agent evaluation records "NO_VALID_QUESTION" instead of crashing. **Disclosure:** (a) was added after seeing that failure on an evaluation topic; no prompt was tuned on it. |
| Colab free GPU quota used up after the two final attempts (18 Dec ~00:25) | not bypassed; no paid upgrade. The final run waits for the quota to return (or a teammate's Colab account) |

## 8. Final V2 run and results (18 Dec 2026)
- **Where:** Colab T4 (15.6 GB) on a second Colab account authorised by the team (the first account's free GPU quota
  was used up; nothing was paid). Notebook `master_notebook.ipynb` from the V2 zip, Run all, 33/33 code cells, no
  tracebacks; finished 01:26 Cairo time. Timestamps "2026-12-17 23:16" inside the result files are the Colab clock (UTC).
- **No code was changed** for this run (the code was frozen after the agent-evaluation robustness fix in section 7).
- **Getting the files to the Mac:** the browser download needs a save dialog, so the 19 result files were printed in
  two temporary cells and copied. **All 19 are byte-identical** to the Colab files (MD5 checked in Colab and on the Mac).
  One copy needed a one-character fix (a trailing space lost in copying) before the checksum matched. The temporary
  cells were deleted before the notebook was saved (73 cells, 33 code, as built). `simulated_learners.png` was
  regenerated on the Mac (`python -m learner.simulate`, no LLM, deterministic; its CSV equals Colab's).
- **Results:** `eval/before_after.md` (rebuilt on the Mac from the copied files, identical to Colab's). Headline:
  18/24 accepted (15 with the level confirmed), first try 4/24, JSON + schema valid 86 %, 0/36 contradicting feedback,
  0 level jumps, 24/90 explanation sentences removed as unsupported, 73 tests pass, e2e 6/7.
- **Problems found in the results (documented, not fixed — no critical execution error):**
  - 2 accepted questions have clearly wrong keys (rubric #6, #18) and the feedback repeats them; 4 more are ambiguous
    (author spot-check, not human evaluation).
  - 2 "accepted" explanations end with an empty "Limitation:" line; one has an empty list item; some citations sit on headings.
  - The agent's reason "answered incorrectly twice in a row" appears 3 times with only one wrong answer in a row;
    the contradiction check missed them (1 other was replaced).
  - The agent's question level went hard → easy for the struggling learner (ASK_HARDER then ASK_EASIER).
  - e2e scenario 1 failed: 2 of 4 topics got the lecture-text fallback.
  - On the same 5 prompts, 3B accepted 5/5 (all first try) vs 1.5B 3/5.

## 9. Still to do by the team (not done by Claude, not marked complete)
- ~~Team names in README / notebook / report.~~ Done 18 Dec (text only).
- Two human raters score `eval/human/rubric_sheet.csv`, then re-run `python scripts/score_rubric.py`.
- ~~Record the demo video and add its link to the README.~~ Done 18 Dec: `demo/DEMO_VIDEO.mp4`.
- Confirm the deadline (17/12 or 19/12) with the TA; create the GitHub repo (private + TA) and submit once.
- ~~Save the executed V2 notebook into `notebooks/master_notebook.ipynb`~~ done 18 Dec 02:11 (73 cells, 33 code cells executed 1–33, 0 errors).

## 10. Part A unchanged
See the `cmp` check result in `docs/audit/partA_unchanged.txt`.
