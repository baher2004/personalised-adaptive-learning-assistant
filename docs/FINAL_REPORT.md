# Final Report: Personalised Adaptive Learning Assistant (NLP Project No. 6)

AASTMT · NLP course · Dr. Hany Hanafy · TA Eng. Belal Sameh · report date 18 Dec 2026 · **version 2 (V2)**

Every number in this report comes from a saved result file. Nothing is estimated, and no human scores are invented.

| Version | What it is | Where its results are |
|---|---|---|
| **V1** (first complete version) | Run on Colab T4, 17 Dec 2026 | Result files in `eval/baseline_v1/` (input to the comparison); executed V1 notebook, zip and backup in the separate archive `~/Desktop/NLP_Project6_Archive/01_V1_first_version_17Dec/` (not part of this submission) |
| **V2** (this version, quality fixes FIX-01 … FIX-08) | Run on Colab T4, 18 Dec 2026, finished 01:26 Cairo time | `eval/partB`, `eval/partC`, `eval/agent`, `eval/before_after.md` |

V2 changes only Parts B and C. **Part A is unchanged**: 64 of Role A's files were compared byte by byte, and only the top README differs (`docs/audit/partA_unchanged.txt`).

## 1. Project overview

The assistant teaches the NLP course from **our own lecture slides**. For each of 4 topics:

1. It **retrieves** the most relevant lecture chunks (Part A, BM25).
2. It **explains** the topic at the learner's level (easy, medium or hard) and cites the chunks it used.
3. It **writes a multiple-choice question** and checks it before showing it.
4. It **grades** the answer with code, not with the LLM.
5. It gives **feedback** that names the right answer and the source page.
6. It **updates a learner profile**, which decides the next level, the next topic and whether to re-explain.

A **tutor agent** (bonus) can also choose the next teaching action itself, but only from the actions the rules allow.

| Part | Owner (registration no.) | Content |
|---|---|---|
| A | Morad Ahmed (231010357) | Knowledge base, preprocessing, chunking, TF-IDF / BM25 / FAISS retrieval, topic classifier (**unchanged**) |
| B | Baher Ghonaim (231011935) | LLM explanations and questions, validation, grading, feedback, learner profile, simulated learners |
| C | Hamza Elsheikh (231001038) | Tutor loop, Streamlit app, tests, master notebook, agent (bonus), submission |

## 2. What each part does

**Part A: retrieval (delivered by Role A, not modified).**
- Data: 6 lecture PDFs, 254 pages. 241 pages were kept and 239 approved.
- Preprocessing: cleaning and lemmatising.
- Chunking: three variants, 180/40 words, 45/10 words and one chunk per slide.
- Representation: TF-IDF, BM25 and two dense embedding models (MiniLM and BGE) in FAISS.
- Active setting: **BM25 on 45/10 chunks, k = 3**. Dense BGE scored better in Role A's evaluation but is not active; Part A was kept as delivered.
- Topic classifier: TF-IDF + logistic regression. DistilBERT was compared and did worse.
- Parts B and C only call `retrieval.retriever.retrieve()`.

**Part B: generation and adaptation (V2).**
- Model: `Qwen/Qwen2.5-1.5B-Instruct` (free, open weights), Hugging Face Transformers, Colab T4 GPU, fp16, temperature 0.3, seed 42.
- **Questions.** The reply is started for the model (`{"question": "`) so it writes JSON. Each candidate question must pass, in order:
  1. JSON + Pydantic format check (4 non-empty options, a key between 0 and 3, a source chunk that was retrieved);
  2. grounding ≥ 0.5 (share of the answer's words found in the lecture context);
  3. a **blind solve**: the model answers without the key and must agree. This is a consistency check only, not proof the key is right;
  4. a **wording check** for the level (easy = recall, medium = a concrete situation, hard = compare / why / trade-off).

  A rejected question is regenerated, at most 4 more times. If every attempt fails and one attempt failed **only** on wording, that otherwise valid question is shown and marked `difficulty_confirmed: False`. Invalid questions are never shown.
- **Explanations.** A level guide per level (easy: short + everyday example; medium: key terms + NLP example; hard: comparison + limitation) and a word limit (100 / 150 / 200). The **program**, not the model, adds the citations: each sentence gets the retrieved chunk it overlaps most (≥ 30 % of its words), and a sentence with no supporting chunk is removed. If too many sentences are unsupported, it tries again (the last try retrieves twice as many chunks). If no try works, the lecture text itself is shown (`fallback`).
- **Grading and feedback.** Grading is `choice == correct_index`. Feedback always starts with "✅ Correct!" or "❌ Not quite — the right answer is: …". If the model's text praises a wrong answer or blames a right one, a fixed template replaces it.
- **Learner profile.** Mastery = share right among the last 5 answers of a topic. Start at easy. **Up one level** after 2 right in a row *and* mastery ≥ 0.6; **down one level** after 2 wrong in a row; **re-explain** after 2 wrong in a row or a wrong answer at easy; **mastered** after 2 right in a row at hard with mastery ≥ 0.75.

**Part C: app and integration.**
- `TutorSession` runs the core loop. The Streamlit app offers Explain, Ask, Submit, feedback, the next step, per-topic mastery bars and Reset, in two modes: core loop or tutor agent.
- **73 fast tests** (Mac and Colab), a **7-scenario end-to-end test** with the real model, and a master notebook (73 cells, 33 code cells, all executed).

## 3. Architecture and workflow

```
Lecture PDFs ─► Part A: preprocess ─► chunk ─► BM25 / TF-IDF / FAISS index
                                                    │ retrieve(topic, k)
Learner ─► Streamlit app ─► TutorSession ───────────┤
              ▲                 │  explain(level) ─► LLM ─► program adds citations, removes unsupported sentences
              │                 │  ask(level)     ─► LLM ─► format → grounding → blind solve → wording ─► MCQ
              │                 │  answer(choice) ─► code grades ─► LLM feedback (template if it contradicts the grade)
              │                 └► learner profile (last-5 mastery, one level at a time) ─► next level / topic / re-explain
              └──────── Tutor agent (bonus): observe ─► rules give allowed actions ─► LLM picks one ─► execute
```

The laptop runs only the tests and the LLM-free parts. Everything with the LLM runs in **Google Colab (free T4 GPU)**: `master_notebook.ipynb` (all evaluations) and `colab_run_app.ipynb` (the app, through Colab's private proxy; no public tunnel).

## 4. The eight fixes, in student language

Each fix: the problem we saw in V1 → what we changed → what V2 measured.

**FIX-01 Progression (no jumps).** In V1 one right answer gave mastery 1/1 = 100 %, so the next question was hard: an easy → hard jump.
- **Change:** the level moves one step at a time and only after 2 answers in a row (two lucky guesses in a row on 4 options happen about 6 % of the time, against 25 % for one). Going up also needs mastery ≥ 0.6, so a learner who is still mostly wrong is not promoted.
- **Measured:** simulated learners, within-topic jumps **10 → 0** and easy → hard after one right answer **10 → 0**; a unit test checks all 256 answer sequences of length 8; e2e scenario 2 shows E, E, M, M, then H.

**FIX-02 Question difficulty.** In V1 the LLM difficulty judge called almost every question "easy".
- **Change:** a separate prompt pattern per level, and a **wording check** that rejects a question whose wording does not fit the level. We tested the LLM judge on 12 questions we labelled ourselves: it was right only **4/12 (33 %)** (easy 4/4, medium 0/4, hard 0/4), so it is only logged, not trusted.
- **Measured:** 15 of the 18 accepted questions passed the wording check. **Careful:** this is the same rule that accepts the questions, so it is not independent proof of difficulty. Whether hard questions are really harder still needs the human rubric.

**FIX-03 Explanations by level.** In V1 all levels were about 200 words and looked alike.
- **Change:** level guides, word limits and token budgets per level.
- **Measured:** mean length easy **90**, medium **119**, hard **155** words (V1: 194 / 198 / 215). Only **5 / 12** explanations kept all their required level lines.

**FIX-04 Feedback never contradicts the grade.** In V1 a wrong answer once got "keep up the good work".
- **Change:** separate prompts for right and wrong answers, a fixed first line with the grade, and a check that swaps in a template if the model's text contradicts the grade.
- **Measured:** **0 / 36** final messages contradict the grade; the model's text was replaced 3 times. **Careful:** this means the feedback agrees with the answer key. When the key itself is wrong (section 7), the feedback repeats the mistake.

**FIX-05 Grounding of explanations.** In V1 one explanation cited nothing, and citations were one "Sources" line.
- **Change:** the program cites each sentence and removes sentences no retrieved chunk supports.
- **Measured:** 12 / 12 explanations cite, 100 % of cited ids were retrieved, 0 unsupported sentences shown; **24 of 90** generated sentences were removed as unsupported. The first three numbers are true by design (the program writes the citations). The useful number is the 24 / 90: the model often writes things the slides do not say. Word overlap does not prove a sentence is true.

**FIX-06 Question reliability.** In V1, 12 of 45 replies broke the schema.
- **Change:** JSON started for the model; a small repair for two known breakages (single-quoted keys, a missing final `}`), counted every time; the same checks as V1 plus the wording check; up to 4 retries instead of 2.
- **Measured:** JSON + schema valid **71 % → 86 %** of replies (11 replies repaired, 4 still failed). Acceptance went **down** (83 % → 75 %, first try 33 % → 17 %), because the checks are stricter. We did not relax any check to raise this number.

**FIX-07 Agent.** In V1 the agent's reason could contradict the learner's state, and ASK_HARDER could skip the profile.
- **Change:** the state is given as plain sentences; ASK_HARDER is only allowed when one more right answer would raise the level anyway; ASK_EASIER only after a wrong answer above easy; a reason that contradicts the state is replaced.
- **Measured:** 13 / 13 valid LLM choices, 1 contradicting reason detected and replaced. **But** the traces show 3 more reasons that say "answered incorrectly twice in a row" when there was only one wrong answer in a row; the detector missed them. Also see the hard → easy drop in section 8.

**FIX-08 Honest documentation.** This report, the README, the notebook and the study guide say what is pending (human evaluation), what is true by design (citation validity), what was not verified (difficulty), and list the limitations (section 10).

## 5. V1 vs V2 results (same inputs)

Both versions used the same 24 question requests (4 topics × 3 levels × 2), the same 12 explanations, the same simulated learners and the same scripted agent learners. The table is generated from the files by `scripts/compare_baseline.py`; it was rebuilt on the Mac from the copied files and is identical to the Colab output.

| Metric | V1 (before) | V2 (after) |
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

**How to read this table fairly:**
- **Retries changed (2 → 4)**, so total acceptance is not directly comparable. First-try acceptance is: it fell from 33 % to 17 % because V2 rejects more (38 wrong-key rejections from the blind solve, 8 wording rejections).
- **Each version ran once**, on 24 questions. A difference of 1–2 questions is within normal run-to-run variation.
- **e2e 6/6 → 6/7 is not like for like.** V2 added a scenario (6: feedback vs grade) and made scenarios 1–3 stricter. Scenario 1 now requires every topic to get an explanation that passed its checks, not the lecture-text fallback; V2 fails it because 2 of 4 topics fell back.
- **The difficulty numbers do not show that V2 questions are harder.** The LLM judge is unreliable (33 % on our labelled questions), and the wording check is the same rule used to accept. Only the human rubric can answer this.
- **1.5B vs 3B, same 5 prompts (V2 checks):** 1.5B accepted 3/5 (0/5 on the first try, 19.3 s per question); **3B accepted 5/5, all on the first try** (59.0 s per question). The 1.5B model was kept as instructed (speed and the brief), but this is the strongest sign that most remaining quality problems come from the small model.

## 6. Targets scorecard

| Target (from the brief; not guaranteed) | V2 result | Status |
|---|---|---|
| Question acceptance ≥ 90 % | 75 % (15/24 = 63 % with the level confirmed) | **Missed** |
| Difficulty agreement ≥ 70 % | Not measurable without humans (judge unreliable; wording check is the gate itself) | **Not verified** (human rubric pending) |
| Citation validity 100 % | 100 % | Met, by construction |
| Zero contradictory feedback | 0 / 36 by the automatic check | Met (for the check; see section 7) |
| Zero level jumps | 0 in the core loop and simulated learners | Met for the core loop. The agent made one hard → easy drop (section 8) |
| All tests pass | 73 / 73 on Colab and on the Mac | Met |
| All e2e scenarios pass | 6 / 7 | **Missed** (scenario 1) |

## 7. Author spot-check of accepted questions (not human evaluation)

We read the 18 accepted questions in `eval/human/rubric_sheet.csv`. This is the authors' own reading, **not** the human evaluation (that needs two raters and is still pending):
- **2 have a clearly wrong key:**
  - **#6** says "stemming and lemmatization" is preferred for handling abbreviations and ellipses (the question's own explanation says abbreviations break *sentence segmentation*; stemming does not deal with that);
  - **#18** says "character-based classification" for longer texts, while the question's own explanation argues for multiclass classification.
- **4 are ambiguous** (another option is also defensible): #3, #5, #8, #11.
- Both wrong ones passed grounding and the blind solve, because the same small model wrote and solved them. The feedback for those questions then repeats the wrong key ("✅ Correct! … stemming and lemmatization is indeed …").

**Conclusion:** "accepted" means "passed our automatic checks", not "correct". The human rubric is required before any claim about question quality.

Explanations show a similar gap:
- 2 of the 5 "accepted" explanations end with an empty "Limitation:" line, so the format check accepts a bare label.
- One has an empty numbered item ("3.") where a sentence was removed.
- Some citations are attached to headings ("Key Technical Terms: [chunk 7]").

## 8. Agentic AI bonus: evidence

**Method:**
1. The agent **observes** the profile and the last result.
2. **Rules** list the safe actions for that state.
3. The **LLM chooses** one and gives a reason. An invalid choice falls back to a rule, and a contradicting reason is replaced.
4. The agent **executes** the action.
5. It loops until a question is asked.

Every decision is in `eval/agent/decision_traces.jsonl`.

| Measure (2 scripted learners × 6 turns, real model) | V2 result |
|---|---|
| Agent steps / steps with a real choice | 14 / 13 |
| Valid LLM choices | **13 / 13**, 0 rule fallbacks |
| Actions used with the real model | ASK_QUESTION 9 · REEXPLAIN_FOCUSED 2 · ASK_HARDER 2 · ASK_EASIER 1 |
| Actions tested **only by unit tests** | EXPLAIN, FINISH, NEXT_TOPIC, RETRIEVE_MORE_AND_EXPLAIN |
| Reasons replaced for contradicting the state | 1 (3 more contradictions not detected, see FIX-07) |
| Mean time per turn | 37.4 s |

| Learner (scripted answers) | Policy | Levels per turn | Teaching actions |
|---|---|---|---|
| struggling (W R R R W W) | agent | E E M M **H E** | 2 |
| struggling | core loop | E E E M M M | 1 |
| strong (all right) | agent | E E M M H H | 0 |
| strong | core loop | E E M M H H | 0 |

**Honest reading:**
- The agent really chooses and executes different actions from the core loop.
- **It does not show better learning.** The answers are scripted, so accuracy is identical (0.5 and 1.0).
- **Hard → easy drop.** For the struggling learner, ASK_HARDER (from medium) gave a hard question, and after the wrong answer ASK_EASIER (from the profile level, medium) gave an easy one. So the question level dropped two steps in a row. Both actions were allowed by the rules, but the "0 jumps" result applies to the core loop, not to the agent's question levels.
- Only one topic was reached in 6 turns, so NEXT_TOPIC was not exercised live.

## 9. Compliance matrix

PASS = done and verified · PARTIAL = done, with a measured weakness · FAIL = not done yet · NOT VERIFIED = cannot be checked by us. **We do not claim complete compliance.**

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Team of exactly 3 | PASS | Morad Ahmed (231010357) (Part A), Baher Ghonaim (231011935) (Part B), Hamza Elsheikh (231001038) (Part C) |
| 2 | At least one advanced NLP technique | PASS | RAG (BM25 + evaluated dense embeddings), validated LLM generation, sentence-level attribution, agent |
| 3 | Preprocessing and text representation | PASS | Part A: cleaning, lemmatising, 3 chunkings, TF-IDF / BM25 / 2 embedding models |
| 4 | Proper evaluation metrics | PASS | accuracy@k, MRR, F1, acceptance, JSON validity, grounding, blind solve, citation validity and coverage, contradiction rate, jump counts, e2e, agent valid-choice rate |
| 5 | Not a basic chatbot | PASS | Own retrieval, validation, deterministic grading, learner profile, agent rules; free local model |
| 6 | Documented .ipynb with saved outputs | PASS | `master_notebook.ipynb` V2: 73 cells, 33 code cells, executed on a T4, no tracebacks |
| 7 | Weights and run files | PASS | Classifier and indexes in the repo; the LLM downloads from Hugging Face |
| 8 | Demo video | PASS | `demo/DEMO_VIDEO.mp4` (7 min 53 s): live screen recordings of the V2 app on free Colab T4 GPUs (18 Dec 2026, three labelled sessions), English captions, waits sped up or cut and marked, plus the saved notebook results |
| 9 | GitHub repo, README, run steps | **PARTIAL** | README complete; `docs/GITHUB_SETUP.md` ready; repo not created (needs the owner's go-ahead) |
| 10 | Download links | PASS | No large files; the video is in the repository (`demo/DEMO_VIDEO.mp4`, 21.5 MB) |
| 11 | Bonus: Agentic AI | PASS | Section 8 (with its limits) |
| 12 | Grounded explanations with references | PARTIAL | Every shown sentence cites a retrieved chunk; 2/4 topics fell back to lecture text in e2e |
| 13 | Explanations adapt to the level | PARTIAL | Lengths 90 / 119 / 155; format followed in 5/12 |
| 14 | Progression step by step, no jumps | PASS (core loop) | 0 jumps; 256-sequence test; e2e 2–3. Agent: one hard → easy drop |
| 15 | Questions really harder at "hard" | **NOT VERIFIED** | Judge unreliable; wording check is the gate. Human rubric pending |
| 16 | Feedback consistent with the grade, explains the mistake | PASS (vs. key) | 0/36 contradictions; correct only as far as the key is correct (section 7) |
| 17 | Validate grounding, correctness, difficulty | PARTIAL | All gated; blind solve and wording are weak checks (2 wrong keys accepted) |
| 18 | Agent executes real actions; rationale consistent | PARTIAL | 13/13 valid; 1 contradiction replaced, 3 missed |
| 19 | Streamlit app on real lecture content | PASS | Walkthrough on Colab: 0 exceptions |
| 20 | Part A unchanged | PASS | 64-file byte check |
| 21 | Human evaluation | **FAIL (human task)** | `eval/human/rubric_sheet.csv` (18 questions) is empty. Never filled by us |
| 22 | Study guide | PASS | `docs/study/STUDY_GUIDE.md` / PDF |
| 23 | Free models only; private material protected | PASS | Open weights, free Colab; raw PDFs not packaged; no public tunnel |
| 24 | Deadline | **NOT VERIFIED** | One document says 17/12, another 19/12 (23:59). Confirm with the TA |

## 10. Known limitations

- **The small model is the main limit.**
  - Wrong-key rejections went up to 38. Two wrong keys were still accepted.
  - 24 of 90 explanation sentences were unsupported.
  - On the same prompts, 3B did clearly better.
- **Automatic checks are not truth.**
  - The blind solve is the same model checking itself.
  - Word overlap does not prove a sentence is true.
  - The citation numbers are true by design.
  - "0 contradictions" means the feedback agrees with the key.
- **Difficulty is not verified.**
  - The LLM judge scored 33 % on labelled questions.
  - The wording check is a keyword rule, which is weak evidence.
  - The wording check's 12/12 is on our own development questions (`eval/dev`), not held-out data.
- **Lower acceptance is a trade-off for stricter checks.**
  - 25 % of requests end without a question. The app then shows "Could not create a valid question, please try again", and the notebook demo cells catch and print the error.
- **Explanation format holes.** Bare "Limitation:" lines, empty list items, and citations on headings.
- **The agent.**
  - Scripted learners only, so no learning gain is shown.
  - 4 of 8 actions were used live.
  - The contradiction detector misses some reasons.
  - One two-level drop in question level.
- **BM25 is not the best retriever measured.** Part A was kept unchanged on purpose.
- **No real students were tested.** No human scores exist yet.

## 11. Remaining tasks before submission (team only)

1. **Confirm the deadline with the TA** (17/12 or 19/12). If it was 17/12, V1 (`~/Desktop/NLP_Project6_Archive/01_V1_first_version_17Dec/NLP_Project6_Main_v1.zip`) is the version that existed by then.
2. **Team names: done** (18 Dec: README, notebook's first Markdown cell and this report; text only, not re-run).
3. **Human rubric:**
   - Two teammates each fill their columns of `eval/human/rubric_sheet.csv` (18 questions, scores 1–5) independently.
   - Then run `python scripts/score_rubric.py` and add the means and kappa to the README.
   - Never fill in scores for someone else.
4. **Demo video: done** (18 Dec: `demo/DEMO_VIDEO.mp4`, linked in the README).
5. **Private GitHub repo + TA access, then submit once.** The commands are in `docs/GITHUB_SETUP.md`. Nothing has been pushed.

## 12. How the results were produced (disclosures)

- **Development vs evaluation data.**
  - Prompt and check changes were tuned on development chunks only (`eval/dev/`, which skips the first 10 chunks per topic) and on 12 author-labelled questions.
  - The evaluation inputs are the same as V1's.
  - Three dev runs were made. Their log, `DEV_RUNS.md`, is in the team's separate archive and is not part of this submission.
  - **One contamination to disclose:** a debug script, run once, generated explanations for "NLP pipeline" with the default query. That is the same input as the final evaluation. The explanation prompts were rewritten afterwards. This was one look, not repeated tuning, but it means the explanation part of the final evaluation is not 100 % untouched.
- **Two aborted final attempts (17–18 Dec).**
  - Attempt 1 crashed on a `}` in our prompt (our bug).
  - Attempt 2 stopped in section 9 because no valid medium question was generated for *Text classification*.
  - After attempt 2 we added the "wording-only failure may be served, marked unconfirmed" rule and made every evaluation cell catch and print errors. The rule was added **after seeing that failure on an evaluation topic**. No prompt was tuned on it.
  - No results from those attempts are used.
- **Final V2 run.**
  - It ran on a second Colab account authorised by the team, because the first account's free GPU quota was used up. Nothing was paid for.
  - The runtime was a Tesla T4 (15.6 GB). The notebook ran top to bottom with no tracebacks.
  - Timestamps inside `e2e_tests.md` and `app_walkthrough.md` ("2026-12-17 23:16") are the **Colab clock (UTC)**, which is 01:16 on 18 Dec Cairo time.
- **How the files reached the Mac.**
  - The browser download needed a save dialog, so each result file was printed in a temporary cell, copied, and **checked with MD5 checksums: all 19 files are byte-identical to the Colab files**.
  - The temporary cells were deleted before the notebook was saved.
  - `simulated_learners.png` was regenerated on the Mac with `python -m learner.simulate`, which needs no LLM and is deterministic. The CSV it produced is identical to Colab's.
- **Mac.** No LLM ran on the Mac. Only the tests and a 20 MB random tiny model on CPU were used, to exercise code paths.
