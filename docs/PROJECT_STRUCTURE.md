# Project structure: who did what, and where it is

This is one runnable project. The parts are kept apart **by folder**, so nothing is copied twice, and every import and path works as it is. All paths below are relative to the project folder `NLP_Project6_Main/`.

## The flow

```
Part A                         Part B                                    Part C
lecture text ─► chunks ─► retrieve(topic, k) ─► explanation / MCQ ─► grade ─► feedback ─► learner profile
(data/, retrieval/)             (generation/)                        (learner/)
                                         ▲                                         │
                                         └── TutorSession loop + Streamlit app (app/) ◄┘
                                     Agentic AI: TutorAgent chooses the next action (agent/)
```

## Part A: knowledge base and retrieval (Role A: Morad Ahmed (231010357), **unchanged as delivered**)

| What | Where |
|---|---|
| Settings | `config.py` |
| Preprocessing, labelling, chunking | `retrieval/preprocess.py`, `retrieval/labeling.py`, `retrieval/chunking.py` |
| Indexes: TF-IDF, BM25, FAISS (MiniLM, BGE) | `retrieval/indexing.py`, `retrieval/build_index.py` |
| The function Parts B and C call | `retrieval/retriever.py` → `retrieve(query, k, topic)` |
| Topic classifier | `retrieval/classifier.py` |
| Retrieval evaluation | `retrieval/evaluation.py` |
| **Dataset** (the only copy) | `data/processed/` (cleaned pages, chunks, preprocessing logs), `data/index/` (indexes) |
| **Trained model** (the only copy) | `models/best_topic_classifier/` |
| Results | `eval/retrieval_*.csv`, `eval/classifier_cv_*.csv`, evaluation set `eval/eval_set*.csv`, `eval/page_split.csv`, `eval/candidates.csv` |
| Role A's own notebook and docs | `notebooks/roleA.ipynb`, `docs/ROLE_A_README.md`, `docs/ROLE_A_HANDOFF.md`, `requirements_roleA.txt`, `BUNDLE_MANIFEST.txt` |
| Proof that Part A is unchanged | `docs/audit/partA_unchanged.txt` (64 files compared byte by byte) |

The `retrieval/*_backup_*.py` files are Role A's own history and are kept so that Part A stays byte-identical. They are not imported.

## Part B: generation, grading and adaptation (Role B: Baher Ghonaim (231011935))

| What | Where |
|---|---|
| Settings (model, thresholds, retries, k) | `bc_config.py` |
| Loading and calling the LLM (Qwen2.5-1.5B-Instruct, Colab GPU) | `generation/llm.py` |
| Choosing the lecture context | `generation/context.py` |
| Question / explanation checks, sentence citations | `generation/validation.py` |
| Explanations, questions, grading, feedback | `generation/generator.py` |
| Prompts | `generation/prompts/*.txt` |
| Learner profile and adaptation rules | `learner/profile.py` |
| Simulated learners | `learner/simulate.py` |
| Results | `eval/partB/`, human rubric sheet `eval/human/rubric_sheet.csv`, judge check data `eval/dev/judge_calibration.csv` |

## Part C: integration, app, tests, notebook (Role C: Hamza Elsheikh (231001038))

| What | Where |
|---|---|
| Core tutor loop (`TutorSession`) | `app/tutor.py` |
| Streamlit app | `app/streamlit_app.py` (how to run: `docs/HOW_TO_RUN_APP.pdf`) |
| Fast tests (73, no LLM) | `tests/` |
| Evaluation and end-to-end scripts | `scripts/eval_generation.py`, `scripts/run_e2e.py`, `scripts/app_walkthrough.py`, `scripts/compare_baseline.py`, `scripts/score_rubric.py` |
| **Final executed notebook** | `notebooks/master_notebook.ipynb` |
| App launcher for Colab | `notebooks/colab_run_app.ipynb` |
| Results | `eval/partC/`, `eval/before_after.md` |

`scripts/make_master_notebook.py` shows how the notebook was assembled. **Do not run it**: it would replace the executed notebook with an empty one.

## Agentic AI (bonus)

| What | Where |
|---|---|
| Tutor agent (observe → allowed actions → LLM chooses → execute) | `agent/tutor_agent.py` |
| Decision prompt | `agent/prompts/decide.txt` |
| Agent tests | `tests/test_agent_rules.py` |
| Agent evaluation | `scripts/eval_agent.py` → `eval/agent/` |
| In the app | Sidebar → "Tutor mode" → "Tutor agent (bonus)" |

## Documents

| Document | Where |
|---|---|
| README (overview + how to run) | `README.md` |
| Final report | `docs/FINAL_REPORT.pdf` (and `.md`) |
| Study guide for the discussion | `docs/study/STUDY_GUIDE.pdf` (and `.md`) |
| How to run the Streamlit app | `docs/HOW_TO_RUN_APP.pdf` (and `.md`) |
| Requirements checklist | `docs/SUBMISSION_CHECKLIST.md` |
| Every fix and its reason | `docs/CHANGELOG_FIXES.md` |
| GitHub steps | `docs/GITHUB_SETUP.md` |
| Demo video | `demo/DEMO_VIDEO.mp4` (linked in `README.md`) |
