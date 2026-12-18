# Personalised Adaptive Learning Assistant

**A RAG + LLM tutor for an NLP course: it explains each lecture topic at the learner's level, quizzes the learner, grades the answer and adapts what comes next.**

Arab Academy for Science, Technology and Maritime Transport (AASTMT) · College of Artificial Intelligence
Natural Language Processing course · Final Project No. 6 · Lecturer: Dr. Hany Hanafy · Teaching assistant: Eng. Belal Sameh

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B--Instruct-6f42c1) ![App](https://img.shields.io/badge/App-Streamlit-FF4B4B) ![GPU](https://img.shields.io/badge/Runs%20on-Google%20Colab%20T4-F9AB00) ![Tests](https://img.shields.io/badge/tests-73%20passed-2ea44f)

| Quick links | |
|---|---|
| Demo video (7 min 53 s) | [`demo/DEMO_VIDEO.mp4`](demo/DEMO_VIDEO.mp4) · also attached to the [v2.0.0 release](../../releases/tag/v2.0.0) |
| Final executed notebook | [`notebooks/master_notebook.ipynb`](notebooks/master_notebook.ipynb) (Colab T4, 18 Dec 2026, 33/33 code cells, 0 errors) |
| Final report | [`docs/FINAL_REPORT.pdf`](docs/FINAL_REPORT.pdf) |
| Run the app | [`docs/HOW_TO_RUN_APP.pdf`](docs/HOW_TO_RUN_APP.pdf) |
| Study guide | [`docs/study/STUDY_GUIDE.pdf`](docs/study/STUDY_GUIDE.pdf) |
| Where each part lives | [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) |
| Requirements checklist | [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md) |

---

## 1. Objectives

1. Build a knowledge base from the course's own lecture slides and retrieve the right passages for a topic (**RAG**).
2. Generate explanations and multiple-choice questions that are **grounded** in those passages and suited to the learner's level.
3. **Grade** answers deterministically and give feedback that cites the lecture.
4. **Adapt** topic and difficulty to the learner's performance, one step at a time.
5. **Bonus (Agentic AI):** a tutor agent that observes the learner, chooses the next teaching action within safe rules, and carries it out.

## 2. Team

| Part | Student (registration no.) | Responsibility |
|---|---|---|
| A | Morad Ahmed (231010357) | Knowledge base, preprocessing, retrieval (TF-IDF / BM25 / FAISS), topic classifier |
| B | Baher Ghoneim (231011935) | Explanation and question generation, validation, grading, feedback, learner profile |
| C | Hamza Elsheikh (231001038) | Tutor loop, Streamlit app, tests, master notebook, agent (bonus), submission |

## 3. Key features

- **Grounded explanations.** Every sentence shown cites a retrieved lecture chunk; "Sources cited" lists the lecture file and page. If no grounded explanation passes the checks, the app shows the lecture text itself instead.
- **Checked multiple-choice questions.** Each question must pass a format check (Pydantic), a source-grounding check and a blind-solve correctness check before the learner sees it.
- **Deterministic grading + lecture-based feedback.** The grade comes from the answer key, never from the LLM. The feedback can never contradict the grade.
- **Adaptive learner profile.** Per-topic mastery and difficulty (easy ↔ medium ↔ hard): up one level after 2 right answers in a row, down one level after 2 wrong (with a focused re-explanation).
- **Tutor agent (bonus).** Rules list the allowed actions for the current learner state; the LLM picks one and gives a reason. If only one action is allowed, it is applied without the LLM and labelled "rule fallback".
- **Free and open.** Open-weight model loaded with Hugging Face Transformers on a free Colab T4 GPU. No paid API, no fine-tuning.

## 4. Architecture

```mermaid
flowchart LR
    subgraph A["Part A: data, retrieval, classification"]
        PDF["Lecture PDFs<br/>(not in repo)"] --> CLEAN["Clean + chunk<br/>(45-word chunks, 10 overlap)"]
        CLEAN --> IDX["BM25 / TF-IDF / FAISS<br/>indexes"]
        CLEAN --> CLS["Topic classifier<br/>TF-IDF + LogReg"]
    end
    subgraph B["Part B: generation, grading, adaptation"]
        GEN["Explanation + MCQ<br/>Qwen2.5-1.5B-Instruct"] --> VAL["Validation<br/>format · grounding · blind solve"]
        GRADE["Deterministic grade<br/>+ LLM feedback"] --> PROF["Learner profile<br/>mastery + difficulty"]
    end
    subgraph C["Part C: app, integration, tests"]
        LOOP["TutorSession loop"] --> UI["Streamlit app"]
        AG["TutorAgent (bonus)"] --> UI
    end
    IDX -->|retrieve chunks with file + page| GEN
    VAL --> LOOP
    LOOP --> GRADE
    PROF --> LOOP
    PROF --> AG
```

### RAG workflow

```mermaid
flowchart LR
    T["Learner picks a topic"] --> R["retrieve(query, k, topic)<br/>active: BM25 on 45_10 chunks"]
    R --> CH["Top-k lecture chunks<br/>(file, page, chunk id)"]
    CH --> P["Prompt at the learner's level<br/>(easy / medium / hard)"]
    P --> L["Qwen2.5-1.5B-Instruct<br/>on a Colab T4"]
    L --> V{"Checks pass?<br/>citations · support · format"}
    V -->|yes| E["Explanation with [chunk N] citations<br/>+ Sources cited (file, page)"]
    V -->|no| F["Show the lecture text itself<br/>(grounding fallback)"]
```

### Adaptive learning workflow

```mermaid
flowchart TD
    Q["Ask a checked MCQ at the current level"] --> A["Learner answers"]
    A --> G["Grade against the key<br/>+ feedback citing the lecture"]
    G --> M["Update mastery<br/>(share of right answers in the last 5)"]
    M --> D{"Last 2 answers?"}
    D -->|2 right| UP["Level up one step<br/>easy → medium → hard"]
    D -->|2 wrong| DOWN["Level down one step<br/>+ focused re-explanation"]
    D -->|otherwise| STAY["Stay at the current level"]
    UP --> Q
    DOWN --> Q
    STAY --> Q
```

### Agentic AI decision workflow (bonus)

```mermaid
flowchart TD
    O["Observe: topic, level, mastery,<br/>answers, the agent's own wrong-answer count"] --> RU["Rules list the ALLOWED actions<br/>(e.g. after 2 wrong: only re-teaching)"]
    RU --> N{"How many allowed?"}
    N -->|one| FB["Apply it directly<br/>label: rule fallback"]
    N -->|several| LLM["LLM chooses one + gives a reason<br/>label: LLM choice"]
    LLM --> CHK{"Valid action?<br/>reason consistent with the state?"}
    CHK -->|yes| ACT["Execute: EXPLAIN · ASK_QUESTION · ASK_EASIER · ASK_HARDER ·<br/>REEXPLAIN_FOCUSED · RETRIEVE_MORE_AND_EXPLAIN · NEXT_TOPIC · FINISH"]
    CHK -->|no| FIX["Fall back to a rule action /<br/>replace the contradicting reason"]
    FB --> ACT
    FIX --> ACT
    ACT --> O
```

## 5. Project structure

One folder per part, one dataset location, one model location, one results location. No duplicated code. Full map: [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

```
├── config.py, retrieval/, notebooks/roleA.ipynb     Part A: preprocessing, chunking, retrieval, classifier (frozen as delivered)
├── data/processed/, data/index/                      Part A: the dataset (cleaned pages, chunks) and the retrieval indexes
├── models/best_topic_classifier/                     Part A: the trained topic classifier
├── bc_config.py                                      Part B/C settings (model, thresholds, k)
├── generation/                                       Part B: llm.py, context.py, validation.py, generator.py, prompts/
├── learner/                                          Part B: profile.py (mastery + adaptation), simulate.py (simulated learners)
├── app/                                              Part C: tutor.py (core loop), streamlit_app.py (web app)
├── scripts/, tests/                                  Part C: evaluation scripts, end-to-end test, app walkthrough, 73 tests
├── agent/                                            Bonus: tutor_agent.py, prompts/decide.txt
├── notebooks/master_notebook.ipynb                   Final executed notebook (all parts)
├── notebooks/colab_run_app.ipynb                     Colab launcher for the Streamlit app
├── eval/                                             All evaluation results (see eval/README.md)
├── docs/                                             Report, study guide, app guide, structure, checklist, change log
└── demo/DEMO_VIDEO.mp4                               Demonstration video
```

## 6. Technologies and models

| Component | Choice |
|---|---|
| Language | Python 3.11 |
| Retrieval | BM25 (`rank-bm25`), TF-IDF (scikit-learn), FAISS with sentence-transformer embeddings |
| Topic classifier | TF-IDF + logistic regression (scikit-learn); DistilBERT compared |
| LLM | `Qwen/Qwen2.5-1.5B-Instruct` (open weights) via Hugging Face Transformers, temperature 0.3, seed 42; `Qwen2.5-3B-Instruct` compared |
| Validation | Pydantic schemas, grounding overlap, blind-solve correctness |
| App | Streamlit, served through Colab's own authenticated proxy |
| Tests | pytest (73 fast tests) + end-to-end scenarios with the real retriever and LLM |
| Compute | Free Google Colab T4 GPU |

## 7. Run it on Google Colab

The LLM needs a GPU; the code refuses to load it on a machine without one and says so.

1. **Make the project zip** (the folder name must stay `NLP_Project6_Main`, because the notebook unzips to `/content/NLP_Project6_Main`):
   ```bash
   zip -r NLP_Project6_Main.zip NLP_Project6_Main -x "*/__pycache__/*" "*/.DS_Store" "*/data/raw/*"
   ```
   When you clone this repository, rename the cloned folder to `NLP_Project6_Main` first.
2. Open [Google Colab](https://colab.research.google.com/) → **File > Upload notebook** → `notebooks/master_notebook.ipynb`.
3. **Runtime > Change runtime type > T4 GPU** (free tier) → **Save** → **Connect**.
4. Upload `NLP_Project6_Main.zip` with the **Files** panel (or place it in `MyDrive/`).
5. **Runtime > Run all.** The first cell unzips the project, installs `requirements-colab.txt` and prints the GPU (`GPU: Tesla T4`). Then Part A, generation, simulated learners, the evaluations (≈ 30–60 min on a T4) and the agent run in order.

> **Do not run `scripts/make_master_notebook.py`.** It rebuilds the notebook without outputs and would overwrite the executed notebook.

**Choosing the model.** Set `os.environ["LLM_MODEL"] = "Qwen/Qwen2.5-3B-Instruct"` before the setup cell to use 3B. **No GPU?** `os.environ["LLM_ALLOW_CPU"] = "1"` (optionally with `Qwen/Qwen2.5-0.5B-Instruct`) runs on the Colab CPU, slowly.

### Run the Streamlit app

1. In Colab (T4 runtime), open `notebooks/colab_run_app.ipynb`, upload the zip and run all cells.
2. The cell output prints a link; the app opens in a new tab through Colab's proxy, which only the signed-in Google account can open. No public tunnel is used.
3. In the app:
   - **Core loop:** choose a topic → **Explain this topic** or **Ask me a question** → answer → feedback and the next step. The sidebar shows mastery and level per topic.
   - **Tutor agent (bonus):** switch *Tutor mode* → **Let the tutor agent decide the next action**. Each action shows its reason and whether it was an *LLM choice* or a *rule fallback*.
   - **Reset profile** clears all progress.

If the app tab stays blank, Streamlit needs `--server.enableCORS false --server.enableXsrfProtection false` behind Colab's proxy; the launcher already sets them. Full guide with screenshots: [`docs/HOW_TO_RUN_APP.pdf`](docs/HOW_TO_RUN_APP.pdf).

### On a laptop (no LLM)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 73 tests
python -m learner.simulate   # simulated learners
```
On macOS, `export OMP_NUM_THREADS=1` before using the dense FAISS indexes.

## 8. Screenshots

Frames from the demonstration video (live V2 app on Colab, 18 Dec 2026).

| | |
|---|---|
| ![App overview](docs/images/demo_01_app_overview.jpg) **App layout:** learner profile, topic, level, controls | ![Explanation with citations](docs/images/demo_02_explanation_citations.jpg) **Explanation** with chunk citations and lecture file/page |
| ![Easy to medium](docs/images/demo_03_easy_to_medium.jpg) **2 right in a row:** easy → medium | ![Medium to easy](docs/images/demo_04_medium_to_easy.jpg) **2 wrong in a row:** medium → easy + re-explanation |
| ![Agent re-explains](docs/images/demo_05_agent_reexplain.jpg) **Agent:** LLM-chosen re-explanation, then a rule-fallback question | ![Agent after two wrong](docs/images/demo_06_agent_two_wrong.jpg) **Agent after 2 wrong:** only re-teaching allowed; grounding fallback to lecture text |

## 9. Demonstration video

[`demo/DEMO_VIDEO.mp4`](demo/DEMO_VIDEO.mp4) (also attached to the [v2.0.0 release](../../releases/tag/v2.0.0)): 7 min 53 s, 1920×1080, H.264, 30 fps, 21.5 MB, English captions, no narration.

- **Chapters:** introduction · Colab GPU setup · app overview · Part A + B in action · adaptive learning · agentic AI · evaluation results · conclusion.
- **Source:** live screen recordings of the V2 app on free Colab T4 GPUs on 18 Dec 2026, from **three separate live sessions**, each labelled on screen. The evaluation chapter shows the saved outputs of the executed notebook.
- **Editing:** waits are sped up (speed shown on screen) or cut (marked "idle time cut"). Colab addresses and account details are blurred. Scores, answers, learner states and agent decisions are exactly as recorded.
- **Honest notes:** the notebook shown (`Untitled0.ipynb`) is a short equivalent of `notebooks/colab_run_app.ipynb` (same unzip, install, GPU check and Streamlit start, without the Drive fallback and extra server flags). Opening Colab and the notebook was not recorded. Small "Clicking" labels near the cursor come from the screen-automation tool used to operate the app.

## 10. Results (V2, saved outputs)

All numbers come from saved result files; nothing is estimated. Part A results are from Role A's own evaluation (Part A is unchanged). Parts B/C and the agent are from the V2 run of `master_notebook.ipynb` on a Colab T4 (18 Dec 2026). Details: [`docs/FINAL_REPORT.pdf`](docs/FINAL_REPORT.pdf) and [`eval/README.md`](eval/README.md).

| Part | V2 result |
|---|---|
| A · Retrieval (active BM25, 45_10), test set | accuracy@3 0.80 · MRR 0.745 (best measured, not active: dense BGE 180_40, accuracy@3 1.00) |
| A · Topic classifier (TF-IDF + LogReg, grouped 5-fold CV) | accuracy 0.904 · macro-F1 0.903 (DistilBERT: 0.413 / 0.296) |
| B · Questions (24 requested: 4 topics × 3 levels × 2) | **18 accepted (75 %)**, 15 with the level confirmed by the wording check · JSON + schema valid 86 % · rejections: 38 wrong key (blind solve), 10 not grounded, 8 format, 8 wording, 4 JSON |
| B · Question difficulty | **Not verified**: the LLM judge was right on only 4/12 author-labelled questions, so it is only logged. Human rubric needed |
| B · Explanations (4 topics × 3 levels) | Every shown sentence cites a retrieved chunk; 24 of 90 generated sentences removed as unsupported · 5 accepted, 4 grounded but format incomplete, 3 fell back to lecture text |
| B · Feedback (36 messages) | 0 contradict the grade (model text replaced by a template 3 times) · an author spot-check found 2 wrong keys among the 18 accepted questions |
| B · 1.5B vs 3B (same 5 prompts) | 1.5B: 3/5 accepted, 19.3 s per question · 3B: 5/5, 59.0 s per question → 1.5B kept |
| B · Simulated learners (4 × 30 answers) | 0 level jumps · always-wrong stays easy with 29 re-explanations · always-right climbs E E M M H H |
| B · Human rubric (2 raters, kappa) | **Pending**: `eval/human/rubric_sheet.csv`, then `python scripts/score_rubric.py` |
| C · Fast tests | **73 passed** |
| C · End-to-end scenarios (real BM25 + real LLM) | **6/7 passed**; scenario 1 fails (2 of 4 topics got the lecture-text fallback) |
| C · Streamlit walkthrough on real lectures | Explain, Ask, wrong answer, feedback, re-explanation, agent turn, **0 exceptions** |
| Agent · 2 scripted learners × 6 turns | 13/13 valid LLM choices, 0 fallbacks · 4 of 8 actions used live; the other 4 tested by unit tests · 1 contradicting reason replaced · no learning gain claimed |

**Successful execution is not the same as correct content.** Automatic checks cannot prove a question key or an explanation sentence is right; that is what the human rubric is for.

### V1 vs V2 (same inputs)

From [`eval/before_after.md`](eval/before_after.md):

| Metric | V1 (17 Dec) | V2 (18 Dec) |
|---|---|---|
| Model replies: JSON + schema valid | 71 % | 86 % |
| Within-topic jumps over one level (simulated) | 10 | 0 |
| Easy → hard after one right answer (simulated) | 10 | 0 |
| Feedback contradicting the grade | not measured | 0/36 |
| Sentences shown without support | not measured | 0 (24 of 90 removed) |
| Explanations with at least one citation | 11/12 | 12/12 |
| Questions accepted | 20/24 | 18/24 (stricter checks) |
| End-to-end scenarios | 6/6 | 6/7 |
| Seconds per question | 11.6 | 16.8 |

## 11. Known limitations

- The active retriever (BM25, 45-word chunks) is not the best one measured (dense BGE was better); it was kept to keep chunk IDs stable.
- A small 1.5B model sometimes writes wrong or ambiguous answer keys (the demo shows one: the "One-hot encoding" key) or breaks the JSON format; validation rejects many, not all.
- The explanation checks (citation validity, word overlap, format) cannot detect every wrong statement; some explanations fall back to lecture text, and end-to-end scenario 1 fails for this reason.
- The agent's LLM-written reason can misstate the state (the demo shows a "twice in a row" reason when the agent's own count was 1).
- Adaptation and agent results use simulated or scripted learners; no study with real students was done. The human rubric is still pending.
- Only 4 lecture topics are teachable; the LLM needs a GPU (Colab).

## 12. Data availability and licensing

- **Lecture material.** `data/processed/` and `data/index/` contain text derived from the course's lecture slides (Part A). The team states that the course lecturer allowed publishing this material with the project (confirmed by the team on 18 Dec 2026). The original lecture PDFs (`data/raw/`) are **not** included. The lecture content remains the property of its authors.
- **Generated content.** Explanations, questions and feedback in `eval/` and in the video were generated by the model from that lecture text.
- **Model.** `Qwen/Qwen2.5-1.5B-Instruct` is downloaded from Hugging Face at run time under its own license; no weights are redistributed here except the small Part A topic classifier.
- **License.** No open-source license is granted for this repository: all rights reserved by the project team. Please contact the team before reusing the code.

## 13. Submission status

- [x] Team names filled in (README, notebook, report)
- [x] `master_notebook.ipynb` V2 executed on a Colab T4 with all outputs saved (18 Dec 2026)
- [x] Demo video made and linked (`demo/DEMO_VIDEO.mp4`)
- [x] GitHub repository created
- [ ] Deadline confirmed with the TA
- [ ] Human rubric filled by 2 teammates and scored
- [ ] Repository link submitted once per team
