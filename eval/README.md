# Evaluation results: what each file is

Every file here was produced by a real run, and nothing was typed in by hand. The final run is V2: `notebooks/master_notebook.ipynb` on a Colab T4, 18 Dec 2026.

**Start with `before_after.md`**: V1 vs V2 on the same inputs.

## Part A: retrieval and classifier (Role A, unchanged)
| File | Content |
|---|---|
| `retrieval_metrics.csv` | accuracy@k, recall@k, MRR for every retriever × chunking × k |
| `retrieval_question_results.csv` | Per-question retrieval results |
| `retrieval_eval_config.csv`, `.json` | Evaluation settings |
| `eval_set.csv` (+ `eval_set_*.csv`, `eval_questions_review.csv`, `eval_source_for_chatgpt.csv`) | The 30 test questions (20 tuning, 10 test), and how they were made and reviewed |
| `page_split.csv`, `candidates.csv` | Page-level tuning/test split; candidate pages |
| `classifier_cv_results.csv`, `classifier_cv_summary.csv` | Topic-classifier grouped 5-fold cross-validation |

## Part B: generation and adaptation (`partB/`)
| File | Content |
|---|---|
| `question_eval_summary.json`, `question_eval_rows.csv`, `generated_questions.jsonl` | 24 question requests: acceptance, rejections, grounding, difficulty, every generated question |
| `judge_check.csv` | LLM difficulty judge vs 12 author-labelled questions (from `dev/judge_calibration.csv`) |
| `explanation_eval.csv`, `explanation_examples.json` | 12 explanations: status, citations, sentences removed, length |
| `feedback_eval.csv` | 36 feedback messages (each accepted question answered right and wrong) |
| `generator_comparison.csv` | Qwen 1.5B vs 3B on the same 5 prompts |
| `simulated_learners_steps.csv`, `simulated_learners_summary.csv`, `simulated_learners.png` | 4 simulated learners × 30 answers |

## Part C: integration (`partC/`)
| File | Content |
|---|---|
| `e2e_tests.md` | 7 end-to-end scenarios with the real retriever and LLM (6/7 passed) |
| `app_walkthrough.md` | Automatic click-through of the Streamlit app (0 exceptions) |

## Agentic AI (`agent/`)
| File | Content |
|---|---|
| `agent_summary.json`, `agent_turns.csv` | Valid-choice rate, fallbacks, actions used |
| `agent_vs_baseline.csv` | Agent vs core loop on the same answers |
| `decision_traces.jsonl` | Every decision with its state, allowed actions and reason |

## Human evaluation (`human/`)
`rubric_sheet.csv` holds 18 accepted questions for 2 human raters. **It is still empty. The team fills it in and then runs `python scripts/score_rubric.py`.** No scores were invented.

## Comparison inputs
| Folder | Why it is here |
|---|---|
| `baseline_v1/` | The V1 (17 Dec) result files. `scripts/compare_baseline.py` reads them to build `before_after.md`, so they must stay |
| `dev/judge_calibration.csv` | 12 author-labelled questions used by `judge_check` |

Timestamps "2026-12-17 23:16" inside `partC/*.md` are the Colab clock (UTC), which is 01:16 on 18 Dec Cairo time.
