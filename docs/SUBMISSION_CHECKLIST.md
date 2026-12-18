# Submission checklist: official requirements and where each is met

Checked on 18 Dec 2026 against this folder.

- ✅ = present and verified.
- ⏳ = a task only the team can do. It is **not** marked done.

## Official requirements (project brief)

| # | Requirement | Status | Where / evidence |
|---|---|---|---|
| 1 | Team of 3 students | ✅ | Part A: Morad Ahmed (231010357) · Part B: Baher Ghonaim (231011935) · Part C and Agentic AI: Hamza Elsheikh (231001038). In the `README.md` table, the notebook's first Markdown cell (text only, not re-run) and `docs/FINAL_REPORT.md` |
| 2 | At least one advanced NLP technique | ✅ | RAG with BM25 and dense embeddings (MiniLM, BGE + FAISS), a Transformer LLM (Qwen2.5-1.5B) with validated generation, sentence-level attribution, LLM agent |
| 3 | Preprocessing and text representation | ✅ | `retrieval/preprocess.py`, `retrieval/chunking.py`, `retrieval/indexing.py`; data in `data/processed/`, `data/index/` |
| 4 | Proper evaluation metrics | ✅ | `eval/README.md` lists every metric file: accuracy@k / MRR, classifier F1, acceptance, JSON validity, grounding, citations, contradiction rate, level jumps, e2e, agent valid-choice rate |
| 5 | Not a basic chatbot | ✅ | Own retrieval and indexes, trained classifier, checks before showing a question, deterministic grading, learner profile, agent |
| 6 | One documented `.ipynb` with saved outputs | ✅ | `notebooks/master_notebook.ipynb`: 73 cells, 33/33 code cells executed in order on a Colab T4 (18 Dec 2026), 0 errors, outputs saved |
| 7 | Files needed to run, including weights | ✅ | Code, `data/`, `models/best_topic_classifier/`, `requirements*.txt`; the LLM downloads from Hugging Face (open weights). Raw lecture PDFs are private and not included; the processed data is enough to run |
| 8 | Demo video | ✅ | `demo/DEMO_VIDEO.mp4` (7 min 53 s, 1080p, 30 fps, English captions, 21.5 MB), linked in `README.md`. Made from live screen recordings of the V2 app running on free Google Colab T4 GPUs (18 Dec 2026, three separate live sessions, each labelled on screen), from the Colab GPU setup to the tutor agent, plus the saved results of the executed notebook. Waits are sped up (speed shown on screen) or cut (marked); Colab addresses and account details are blurred. Verified: plays to the end without decode errors |
| 9 | Bonus: Agentic AI | ✅ | `agent/`, `tests/test_agent_rules.py`, `eval/agent/`, notebook section on the agent |
| 10 | GitHub repo with README, run steps and links | ⏳ | `README.md` is complete with run steps. **The repo is not created yet** (steps in `docs/GITHUB_SETUP.md`; keep it private and add the TA) |
| 11 | One submission per team | ⏳ | Team task |
| 12 | Deadline | ⏳ | Two documents disagree (17/12 or 19/12, 23:59): **confirm with the TA** |

## Requested structure (organisation)

| Requirement | Status | Where |
|---|---|---|
| One project folder | ✅ | `NLP_Project6_Main/` (history is in a separate archive, outside this folder) |
| One final executed notebook | ✅ | `notebooks/master_notebook.ipynb` (`roleA.ipynb` is Role A's Part A notebook; `colab_run_app.ipynb` only starts the app) |
| Part A / B / C / Agentic AI clearly separated | ✅ | By folder, with no copied code: `docs/PROJECT_STRUCTURE.md` and the README table |
| One dataset location | ✅ | `data/` |
| One model location | ✅ | `models/` (the LLM is downloaded from Hugging Face, not stored) |
| Evaluation results organised | ✅ | `eval/` with `eval/README.md` |
| One README with how to run | ✅ | `README.md` |
| Final report | ✅ | `docs/FINAL_REPORT.pdf` |
| Study guide | ✅ | `docs/study/STUDY_GUIDE.pdf` |
| Demo video or link | ✅ | `demo/DEMO_VIDEO.mp4`, linked in `README.md` |

## Checks run on this folder (18 Dec 2026)

- **Tests:** `python -m pytest -q` → **73 passed**.
- **Part A:** 64 of Role A's files compared byte by byte with Role A's bundle. Only the top `README.md` differs (it is the team README; Role A's is kept in `docs/ROLE_A_README.md`).
- **Notebook:** identical to the notebook downloaded from the Colab run, except the team names typed into the first Markdown cell (text only). All code cells, outputs and execution counts are unchanged; it was not re-run or regenerated.
- **Paths:** every path the notebooks and settings use exists, except `data/raw`, the private PDFs, which are excluded on purpose. Every module imports. The before/after comparison script finds all its input files.
- **Colab setup:** the notebook expects `NLP_Project6_Main.zip`, which unzips to `/content/NLP_Project6_Main`. The folder name was kept exactly for this reason.

## Human evaluation

`eval/human/rubric_sheet.csv` (18 questions) is still empty. ⏳ Two teammates score it independently, then run `python scripts/score_rubric.py`. No scores were invented.
