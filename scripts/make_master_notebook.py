"""Build notebooks/master_notebook.ipynb (Part C).

Role A's sections are copied cell-by-cell from notebooks/roleA.ipynb (unchanged).
Parts B, C and the agent are added around them. Then run:
    jupyter nbconvert --to notebook --execute --inplace notebooks/master_notebook.ipynb
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
role_a = json.loads((ROOT / "notebooks" / "roleA.ipynb").read_text(encoding="utf-8"))["cells"]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


def role_a_cells(first, last):
    """Copy Role A cells [first, last] exactly (outputs are recomputed when the notebook runs)."""
    for c in role_a[first:last + 1]:
        src = "".join(c["source"])
        (md if c["cell_type"] == "markdown" else code)(src)


# ------------------------------------------------------------------------------------------
md("""
# Personalised Adaptive Learning Assistant (RAG + LLM)
**NLP Final Project — Idea No. 6** · Arab Academy for Science, Technology and Maritime Transport, College of AI
Lecturer: Dr. Hany Hanafy · Teaching Assistant: Eng. Belal Sameh

| Role | Student | Part |
|---|---|---|
| A | _(name)_ | Knowledge base, preprocessing, retrieval, topic classifier |
| B | _(name)_ | Generation, grading, feedback, learner profile and adaptation |
| C | _(name)_ | App, integration, tests, notebook, agent (bonus), submission |

**How to run this notebook:** in **Google Colab with a GPU runtime** (Runtime > Change runtime type > T4 GPU).
Upload `NLP_Project6_Main.zip` with Colab's Files panel (or keep it in `MyDrive/`), open this notebook in Colab and choose *Run all*
(details in `README.md`). The LLM (Qwen2.5-Instruct, open weights) runs on the Colab GPU with Hugging Face Transformers.
All results below are real outputs of this run or of the saved evaluation scripts (named in each section).
""")
md("""
### Setup
Fixes the project path, random seed and thread setting, prints the configuration of every part,
and checks that a GPU is available for the LLM. In Colab the first cell mounts Google Drive, unzips the project
and installs the few packages Colab does not already have (`requirements-colab.txt`).
""")
code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not os.path.isdir("/content/NLP_Project6_Main"):
        zip_path = "/content/NLP_Project6_Main.zip"                      # uploaded with Colab's Files panel
        if not os.path.exists(zip_path):
            from google.colab import drive                               # or kept in Google Drive
            drive.mount("/content/drive")
            zip_path = "/content/drive/MyDrive/NLP_Project6_Main.zip"
        subprocess.run(["unzip", "-q", zip_path, "-d", "/content"], check=True)
    os.chdir("/content/NLP_Project6_Main")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)

# Check the execution environment BEFORE any heavy step
import torch
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}, {gpu.total_memory / 1e9:.1f} GB")
else:
    print("NO GPU: the LLM cells (sections 7-11) cannot run here. Use a Colab GPU runtime.")
""")
code("""
import os, sys, json, random
os.environ.setdefault("OMP_NUM_THREADS", "1")      # avoids a FAISS/PyTorch thread crash on macOS
from pathlib import Path
PROJECT_ROOT = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "config.py").is_file())
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT / "notebooks")

import numpy as np, pandas as pd
from IPython.display import display, Markdown, Image
pd.set_option("display.max_colwidth", 120)

import config                     # Part A settings (unchanged)
import bc_config as C             # Part B/C settings
random.seed(C.SEED); np.random.seed(C.SEED)

print("Project root:", PROJECT_ROOT)
print("Part A: chunk variant =", config.CHUNK_VARIANT_ACTIVE, "| retrieval =", config.RETRIEVAL_METHOD,
      "| k =", config.DEFAULT_K)
print("Part B/C:", {k: getattr(C, k) for k in ["GEN_MODEL", "COMPARE_MODEL", "TEMPERATURE", "SEED",
      "CONTEXT_K", "MIN_CHUNK_WORDS", "MAX_RETRIES", "MIN_GROUNDING", "WINDOW", "STEP_STREAK",
      "PROMOTE_MIN_MASTERY", "MASTERED_FROM", "EXPLANATION_MAX_WORDS", "MIN_CITATION_SUPPORT"]})
from generation.llm import llm_is_available
print("GPU available for the LLM:", llm_is_available())


def save_results():
    # zip the Part B/C/agent results; called after every evaluation, so a later crash loses nothing
    if "google.colab" not in sys.modules:
        return
    import zipfile
    target = ("/content/drive/MyDrive" if os.path.isdir("/content/drive/MyDrive") else "/content") + "/NLP_Project6_results.zip"
    with zipfile.ZipFile(target, "w") as z:
        for folder in ["eval/partB", "eval/partC", "eval/agent", "eval/human", "eval/dev"]:
            for f in (PROJECT_ROOT / folder).rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(PROJECT_ROOT))
        for f in ["eval/before_after.csv", "eval/before_after.md"]:
            if (PROJECT_ROOT / f).exists():
                z.write(PROJECT_ROOT / f, f)
    print("Results saved to", target)
""")

# ------------------------------------------------------------------------------------------
md("""
## 1. Objectives and overview
**Problem.** Students study the same lecture slides in the same way, whatever they already know.
A good tutor explains at the right level, checks understanding, and focuses on what the student gets wrong.

**Goal.** Build an assistant that teaches the *NLP course itself* (6 lecture PDFs) and adapts to each learner:
1. **Retrieve** the lecture chunks for a topic (RAG — retrieval-augmented generation).
2. **Explain** the topic with an open LLM (run by us on a Colab GPU), using only those chunks, at the learner's level.
3. **Ask** a multiple-choice question, validated for format, grounding, answer correctness and difficulty.
4. **Grade** deterministically and give **feedback** adapted to the learner.
5. **Adapt**: a learner profile tracks mastery per topic and chooses the next topic and difficulty.
6. **Bonus — Agentic AI:** a tutor agent that observes the learner, chooses the next learning action and executes it.

**Not a chatbot / API wrapper:** our own preprocessing, indexes and retrieval, a trained topic classifier,
an open model we run ourselves with Hugging Face Transformers (no paid API), our own validation, grading, learner model and agent.
""")
md("""
## 2. Architecture and shared contract
```
Lecture PDFs -> clean -> chunk -> TF-IDF / BM25 / FAISS indexes, topic classifier     (Part A)
                                         |
Learner picks topic -> retrieve(query, k, topic)                                       (Part A)
                                         |
explanation + MCQ generated from the chunks (Qwen2.5-1.5B-Instruct), question validated (Part B)
                                         |
learner answers -> deterministic grade + adapted feedback                              (Part B)
                                         |
LearnerProfile.update -> next_step(): topic + difficulty (+ re-explain)                (Part B)
                                         |
TutorSession loop, Streamlit app, tests, notebook  |  Tutor agent (bonus)              (Part C)
```
**Shared contract (Team Work Plan v2, unchanged):**
```python
retrieve(query: str, k: int = 3, topic: str | None = None) -> list[dict]   # chunk_id, source, page, topic, text, score
list_topics() -> list[str]
generate_explanation(chunks: list[dict], level: str) -> str               # easy | medium | hard
generate_question(chunks: list[dict], difficulty: str) -> dict            # question, options[4], correct_index, explanation, source_chunk_id
grade_answer(question: dict, learner_choice: int) -> dict                 # correct, feedback
class LearnerProfile: update(topic, correct) / next_step() -> {topic, difficulty} / to_dict()
```
Part A is used **exactly as delivered** (BM25 over the `45_10` chunks). Parts B/C import its real retriever
(`retrieval.retriever`) and keep their own settings in `bc_config.py`.
""")

# ------------------------------------------------------------------------------------------
md("""
---
# Part A — Knowledge base, preprocessing, retrieval and topic classifier
*(Role A's notebook sections, copied unchanged. They load the saved artifacts; set `FORCE_RERUN = True`
in a cell to rebuild it. Full preprocessing needs the original PDFs in `data/raw/`.)*
""")
code("""
import logging
logging.basicConfig(level=logging.WARNING)
""")
role_a_cells(2, 16)

# ------------------------------------------------------------------------------------------
md("""
---
# Part B — Generation, grading, feedback and adaptation
## 7. Generation
**Generator.** `Qwen/Qwen2.5-1.5B-Instruct` (open weights), loaded with **Hugging Face Transformers** in half
precision on the Colab GPU (the team's 8 GB laptops are too small to run it comfortably). `Qwen/Qwen2.5-3B-Instruct`
was compared on the same prompts (section 10.3). For JSON answers we write the start of the answer ourselves
(`{"question": "` - a "prefill"), so the model has to continue a JSON object; the text is then parsed and validated.
The 1.5B model still breaks the JSON shape sometimes, which is why every question is validated and retried.
No fine-tuning: the course knowledge comes from retrieval, and we have no labelled training data.

**Context.** Part A's `retrieve()` (BM25) returns chunks of one topic. Chunks under 10 words (slide titles only)
are dropped and the LLM receives `k = 5` chunks, numbered `[chunk N]` with file and page.
For questions, the tutor rotates through the topic's chunks so questions are not always about the same slide.

**Prompts** are text files in `generation/prompts/`. Each level has its own instructions
(`question_easy/medium/hard.txt`, `explanation_easy/medium/hard.txt`), and feedback has one prompt for a right and
one for a wrong answer.
""")
code("""
for name in ["question.txt", "question_medium.txt", "question_hard.txt", "explanation.txt",
             "explanation_easy.txt", "explanation_hard.txt", "feedback_wrong.txt", "difficulty_judge.txt"]:
    print(f"===== {name} =====")
    print((C.PROMPTS_DIR / name).read_text())
""")
md("""
### 7.1 Explanations adapted to the learner's level, with checked sources
Each level has its own format, not only another length:
- **easy:** 3–4 simple sentences and an *Everyday example* (≤ 100 words);
- **medium:** 2–3 key technical terms and an *NLP example* from the lecture (≤ 150 words);
- **hard:** technical reasoning, a *Comparison* and a *Limitation* (≤ 200 words).

**Citations are added by the program, not by the model.** The 1.5B model did not write reliable `[chunk N]` tags
(development run: none of 12 explanations had one). `attribute()` checks every generated sentence against the
retrieved chunks:
- It cites the chunk that contains the most of the sentence's content words, if that chunk has at least 30% of them.
- Sentences that no chunk supports (for example an invented graph) are **removed** and counted.

`explain_validated()` then checks the format lines of the level and the length.
- If more than a third of the sentences had to be removed, or the format is wrong, it tries again.
- The last try retrieves twice as many chunks.
- If no try is supported, it shows the lecture text itself (`fallback`).

Because the program picks the citations, "100% valid citations" is true **by design**. The informative numbers are:
- how many sentences were removed;
- how often it fell back.

**Word overlap does not prove that a sentence is true.** The human check is still needed.
""")
code("""
from generation.context import context_for_explanation, context_for_question, learning_topics
from generation.generator import explain_validated, generate_question, grade_answer
for level in ["easy", "medium", "hard"]:
    e = explain_validated("Text representation", level)
    display(Markdown(f"**Level: {level}** · status: `{e['status']}` · attempts: {e['attempts']} · "
                     f"{e['report']['words']} words · cited chunks: {[c['chunk_id'] for c in e['cited']]}\\n\\n{e['text']}"))
    if e["problems"]:
        print("problems of the shown text:", e["problems"])
""")
md("""
### 7.2 Question generation and validation
Each question must pass **all** checks, otherwise it is regenerated (up to 4 retries, `MAX_RETRIES`):
1. **Format** — Pydantic schema: exactly 4 different options, `correct_index` 0–3, `source_chunk_id` is a chunk we gave.
2. **Source grounding** — at least 50% of the content words of the correct option appear in the lecture context.
3. **Answer correctness** — *blind solve*: the model answers the question again from the context **without the key**;
   it must choose the same option and confirm the context answers it.
4. **Difficulty**: each level has its own prompt with a reasoning pattern
   (easy = recall, medium = apply to a described situation, hard = compare / analyse / trade-off).
   - **The gate is a simple wording check** (`structure_level`): a hard question must ask *why*, *compare*, or about a
     *limitation / trade-off*; a medium question must describe a situation; otherwise it counts as easy.
   - It checks the **form** the level asks for, not how hard the question really is for a student.
   - An LLM judge also labels every accepted question, but **only for the record**. On 12 author-labelled questions it
     called almost everything "easy" (section 10.3), so it is not allowed to decide.
   - A wording mismatch only triggers a retry. If every attempt fails and one failed **only** on wording, that
     otherwise valid question is served and marked `difficulty_confirmed: False`.
     - Format, grounding and the blind-solve answer check are never relaxed.
     - Section 10.3 reports how many accepted questions had their level confirmed.
   - The human raters are the independent check.
""")
code("""
from generation.generator import QuestionGenerationError
used = []
for _ in range(3):                         # like the app: if one lecture context fails, try the next one
    focus_id, q_chunks = context_for_question("NLP pipeline", used)
    used.append(focus_id)
    try:
        question = generate_question(q_chunks, "medium")
        break
    except QuestionGenerationError as error:
        print("Context", focus_id, "rejected:", str(error)[:300], "\\n")
print(json.dumps({k: question[k] for k in ["question", "options", "correct_index", "explanation",
                                           "source_chunk_id", "source", "page", "attempts", "checks"]}, indent=1))
""")
md("""
### 7.3 Grading and adapted feedback
Grading is deterministic: `correct = (learner_choice == correct_index)`. The LLM only writes the feedback text,
with one prompt for a right answer and one for a wrong answer, adapted to the level.
A simple word check then makes sure the text does not contradict the grade (for example no "well done" after a wrong answer).
If it does, a fixed template is used instead (`feedback_source` shows which one was used).
""")
code("""
wrong_choice = (question["correct_index"] + 1) % 4
print("Learner chose:", question["options"][wrong_choice])
for choice in [wrong_choice, question["correct_index"]]:
    g = grade_answer(question, choice, chunks=q_chunks)
    print(f"correct={g['correct']}  feedback_source={g['feedback_source']}\\n{g['feedback']}\\n")
""")

md("""
## 8. Learner model and adaptation rules
For every topic: **mastery = share of correct answers in the last 5 answers** (unchanged).
The difficulty moves **one step at a time** (corrected rule; the first version let one right answer jump from easy to hard,
because 1/1 = 100%):

| Rule | When |
|---|---|
| start | every topic starts at **easy** |
| one level **up** (easy → medium → hard) | 2 right answers in a row at the current level **and** mastery ≥ 0.6 |
| one level **down** | 2 wrong answers in a row at the current level |
| **re-explain** (focused on the missed question) | after 2 wrong answers in a row, or a wrong answer at easy |
| **mastered** → next topic (which starts at easy) | 2 right answers in a row at hard **and** mastery ≥ 0.75 |

**Why 2 in a row:**
- With 4 options, one right answer can be a lucky guess (a 25% chance). Two lucky guesses in a row happen only about 6% of the time.
- One slip is not a reason to go down.

**Why 0.6:** most of the recent answers (3 of 5) must be right. Reaching hard needs at least 4 answers.
`tests/test_core.py` checks all 256 sequences of 8 answers: the level never skips a step, and a mastered topic is always at hard with mastery ≥ 0.75.
""")
code("""
from learner.profile import LearnerProfile
p = LearnerProfile(learning_topics())
t = p.topics[0]
for answer in [True, False, False, True, True, True, True, True, True]:
    p.update(t, answer)
    print(f"answer={'right' if answer else 'wrong':5}  mastery={p.mastery(t):.2f}  next_step={p.next_step()}")
""")
md("""
### 8.1 Simulated learners — proof that the profile adapts
Four **simulated** learners (not real students) answer 30 questions each; their answers go through the real
profile rules (`python -m learner.simulate`).
""")
code("""
from learner.simulate import run_all, plot
steps, summary = run_all()
display(summary)
plot(steps, C.EVAL_B_DIR / "simulated_learners.png")
display(Image(filename=str(C.EVAL_B_DIR / "simulated_learners.png")))
""")

# ------------------------------------------------------------------------------------------
md("""
---
# Part C — Implementation, integration and evaluation
## 9. Implementation: one full learning session (real retrieval + real LLM)
`app/tutor.py` (`TutorSession`) runs the core loop used by the Streamlit app (`streamlit run app/streamlit_app.py`).
Below, the learner answers the first two questions **right** and then two **wrong**, so we can watch the level change.
""")
code("""
from app.tutor import TutorSession
s = TutorSession()
topic = "Text classification"
e = s.explain(topic)
display(Markdown(f"**Explanation ({e['level']}, status {e['status']})**\\n\\n{e['text']}"))
print("Cited sources:", [(c['chunk_id'], c['source'], c['page']) for c in e['cited']])
from generation.generator import QuestionGenerationError
for plan in [True, True, False, False]:
    try:
        q = s.ask(topic)
    except QuestionGenerationError as error:          # shown, not hidden: the demo stops here
        print("\\nNo valid question could be generated:", str(error)[:400])
        break
    choice = q["correct_index"] if plan else (q["correct_index"] + 1) % 4
    r = s.answer(choice)
    print(f"\\n[{q['difficulty']}] {q['question']}")
    for i, o in enumerate(q['options']):
        print(f"   {i}. {o}{'   <- key' if i == q['correct_index'] else ''}")
    print("learner chose", choice, "->", "RIGHT" if r["correct"] else "WRONG")
    print("feedback:", r["feedback"][:400], f"[{r['feedback_source']}]")
    print("next step:", r["next_step"])
    topic = r["next_step"]["topic"]
    if r["next_step"]["reexplain"]:
        e = s.explain(topic, focus=s.last_missed)
        display(Markdown(f"**Re-explanation focused on the missed question ({e['level']})**\\n\\n{e['text']}"))
display(pd.DataFrame(s.profile.to_dict()["topics"]).T)
""")

# ------------------------------------------------------------------------------------------
md("""
## 10. Evaluation results
All numbers come from real runs: Role A's retrieval and classifier experiments, `scripts/eval_generation.py`,
`learner/simulate.py`, `scripts/run_e2e.py`, `pytest`, the human rubric (`scripts/score_rubric.py`) and
`scripts/eval_agent.py` (section 11).
### 10.1 Retrieval (Part A)
""")
role_a_cells(17, 21)
md("### 10.2 Topic classifier (Part A)")
code("""
display(pd.read_csv(PROJECT_ROOT / "eval" / "classifier_cv_summary.csv"))
""")
md("""
### 10.3 Question, explanation and feedback quality (Part B), on the real lectures
The **same inputs as the baseline run**: 24 questions (4 topics × 3 levels × 2, seed 42, same chunk rotation) and
12 explanations (4 topics × 3 levels). The prompts were developed on *other* lecture chunks (`--dev` mode,
results in `eval/dev/`), not on these.

What the numbers mean:
- *JSON parsed* = the model's reply could be read as JSON.
- *JSON + schema valid* = it also had exactly the required fields.
- *Candidate difficulty agreement* = the wording level of every question that passed all **other** checks, measured
  **before** the difficulty gate. Measured after the gate it would be 100% by construction, so it would prove nothing.
- *LLM judge agreement* = the small judge's label for the accepted questions (logged, not used).
- *Judge check* = the judge and the wording rule on 12 questions whose level the authors wrote down. This is
  development data, not human evaluation. The authors also wrote the wording rule, so its score there is weak evidence.
- *Feedback* = every accepted question is answered once right and once wrong.

The next cell **runs the evaluation now** on the Colab GPU (about 20–40 minutes on a T4). `runpy` runs the script
inside this notebook's Python process, so the model already loaded above is reused instead of loaded again.
""")
code("""
import runpy
try:
    _ = runpy.run_path(str(PROJECT_ROOT / "scripts" / "eval_generation.py"), run_name="__main__")
except Exception:                       # print the error and let the next cells run
    import traceback; traceback.print_exc()
save_results()
""")
code("""
summary = json.loads((C.EVAL_B_DIR / "question_eval_summary.json").read_text())
for part in ["questions", "feedback", "difficulty_judge_check"]:
    display(Markdown(f"**{part}**"))
    display(pd.DataFrame([{k: str(v) for k, v in summary[part].items()}]).T.rename(columns={0: "value"}))
rows = pd.read_csv(C.EVAL_B_DIR / "question_eval_rows.csv")
display(rows.groupby("difficulty")[["accepted", "attempts", "grounding", "seconds"]].mean().round(2))
display(pd.read_csv(C.EVAL_B_DIR / "feedback_eval.csv")[["difficulty", "answer", "feedback_source", "feedback"]].head(6))
print("Generator comparison (5 identical prompts per model):")
display(pd.read_csv(C.EVAL_B_DIR / "generator_comparison.csv"))
""")
md("""
### 10.4 Do explanations really change with the level?
Each explanation has a *status*:
- `accepted`: all checks passed.
- `grounded_only`: the sources were fine but the format or length was not.
- `fallback`: the lecture text was shown instead.

The citation numbers:
- *Has a citation* (coverage of explanations): the explanation cites at least one chunk.
- *Citation validity*: the share of cited ids that were really retrieved.
- *Sentence coverage*: the share of sentences that carry a citation.
- *Unsupported*: cited sentences whose chunk does not contain their words. This is 0 by design, because
  unsupported sentences are removed. The *removed* count is the informative number.

These checks look at sources and format. They do **not** prove that the content is correct.
""")
code("""
expl = pd.read_csv(C.EVAL_B_DIR / "explanation_eval.csv")
display(expl[["topic", "level", "status", "attempts", "words", "cited_chunks", "citation_validity",
              "sentence_citation_coverage", "fact_sentences", "unsupported_removed", "format_ok", "problems"]])
display(expl.groupby("level")[["words", "sentence_citation_coverage", "unsupported_sentences"]].mean().round(2)
        .reindex(["easy", "medium", "hard"]))
""")
md("""
### 10.5 Human rubric (two raters)
Two teammates independently scored 20 generated questions (1–5) for grounding, correctness of the key,
clarity and difficulty (`eval/human/rubric_sheet.csv`). Agreement is reported with quadratic-weighted Cohen's kappa.
""")
code("""
from scripts.score_rubric import score
rubric = score()
display(rubric)
if (rubric["status"] != "scored").any():
    print("Rubric not fully scored yet - fill eval/human/rubric_sheet.csv and re-run this cell.")
""")
md("""
### 10.6 System tests (Part C)
Fast tests (no LLM): Part A contract, question validation, deterministic grading, profile rules, agent rules.
End-to-end scenarios with the real retriever and LLM: `scripts/run_e2e.py`.
""")
code("""
import subprocess
print(subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout[-600:])
try:
    _ = runpy.run_path(str(PROJECT_ROOT / "scripts" / "run_e2e.py"), run_name="__main__")      # real LLM, same process
except Exception:                       # print the error and let the next cells run
    import traceback; traceback.print_exc()
save_results()
display(Markdown((C.EVAL_C_DIR / "e2e_tests.md").read_text()))
""")
md("""
### 10.7 The Streamlit app on the real lectures
`scripts/app_walkthrough.py` clicks through the real app with Streamlit's own test tool (AppTest):
Explain → Ask → a **wrong** answer → feedback → focused re-explanation → one tutor-agent turn.
""")
code("""
try:
    _ = runpy.run_path(str(PROJECT_ROOT / "scripts" / "app_walkthrough.py"), run_name="__main__")
except Exception:                       # print the error and let the next cells run
    import traceback; traceback.print_exc()
save_results()
""")

# ------------------------------------------------------------------------------------------
md("""
---
## 11. Agentic AI (bonus): the tutor agent
### 11.1 Methodology
The core loop always does the same thing (explain → ask → grade). The **tutor agent** instead decides, at every
step, which learning action helps this learner most, **and executes it** with real tools. Mechanism (approved by the team):

1. **Observe** the learner state: topic, mastery, level, last result, wrong answers in a row, whether the topic was
   explained, whether the topic is mastered.
2. **Rules (guard-rails)** compute the *allowed* actions. For example:
   - a learner who failed twice in a row **must be re-taught** before more questions;
   - *ask harder* is allowed only when **one more right answer would move the learner up anyway**, so the agent
     can never skip the profile's step-by-step progression;
   - *ask easier* is allowed only after a wrong answer above easy;
   - a mastered topic allows *move on* or *keep testing*.
3. **Decide:** the LLM gets the state as plain sentences, chooses one allowed action and writes a one-sentence reason.
   - If its answer is not an allowed action, the first allowed action is used (**rule fallback**).
   - If its *reason* states the opposite of the real state (for example "answered correctly" after a wrong answer),
     the action is kept but the reason is replaced by the rule's reason and counted.
   - Both cases are logged.
4. **Act:** the agent executes the action, then observes again, until it has asked the learner a question.

| Action | Tool it executes |
|---|---|
| EXPLAIN | retrieve + explain at the learner's level |
| REEXPLAIN_FOCUSED | retrieve with the missed question as the query + explain focused on that gap |
| RETRIEVE_MORE_AND_EXPLAIN | retrieve **twice as many** chunks about the missed idea + checked explanation |
| ASK_QUESTION / ASK_EASIER / ASK_HARDER | generate + validate a question at the same / one lower / one higher level |
| NEXT_TOPIC | switch to the weakest topic not mastered yet + explain it |
| FINISH | stop when every topic is mastered |
""")
code("""
from agent.tutor_agent import TutorAgent, ACTIONS
import inspect
print(inspect.getsource(TutorAgent.allowed_actions))
print((C.AGENT_PROMPTS_DIR / "decide.txt").read_text())
""")
md("""
### 11.2 Implementation demo — real decisions and real actions
A fresh session. The learner answers the first question **wrong** and the second **wrong** again;
watch the agent change its actions (the first turn has no history).
""")
code("""
agent = TutorAgent(TutorSession())
for turn, learner_is_right in enumerate([False, False, True], 1):
    try:
        events = agent.run_until_question()
    except Exception as error:                        # shown, not hidden: the demo stops here
        print(f"\\n=== Turn {turn}: the agent could not produce a question: {str(error)[:400]}")
        break
    print(f"\\n=== Turn {turn} ===")
    for ev in events:
        print(f"allowed={ev['allowed']}\\n  -> {ev['action']}  [{ev['chosen_by']}]  reason: {ev['reason']}")
        if ev.get("explanation"):
            print("     explanation:", ev["explanation"]["text"][:250].replace("\\n", " "), "...")
    q = agent.s.question
    print(f"  question [{q['difficulty']}]: {q['question']}")
    choice = q["correct_index"] if learner_is_right else (q["correct_index"] + 1) % 4
    r = agent.receive_answer(choice)
    print("  learner", "RIGHT" if r["correct"] else "WRONG", "| mastery now", round(agent.s.profile.mastery(q['topic']), 2))
""")
md("""
### 11.3 Evaluation (`scripts/eval_agent.py`)
Two **simulated** learners (30% and 90% correct, fixed random seed) each answer 6 of the agent's real questions.
The **baseline** is the core loop without the agent, replayed on exactly the same right/wrong sequence
(its actions do not depend on generated text, so no content needs to be generated for it).
""")
code("""
try:
    _ = runpy.run_path(str(PROJECT_ROOT / "scripts" / "eval_agent.py"), run_name="__main__")   # real agent runs (GPU)
except Exception:                       # print the error and let the next cells run
    import traceback; traceback.print_exc()
save_results()
""")
code("""
agent_summary = json.loads((C.EVAL_AGENT_DIR / "agent_summary.json").read_text())
display(pd.DataFrame([{k: v for k, v in agent_summary.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
print("Actions chosen:", agent_summary["action_counts"])
print("Used with the real model:", agent_summary["actions_used_with_real_model"])
print("Tested only by unit tests (tests/test_agent_rules.py):", agent_summary["actions_tested_only_by_unit_tests"])
print("Answer sequences:", agent_summary["answer_sequences"])
display(pd.read_csv(C.EVAL_AGENT_DIR / "agent_vs_baseline.csv"))
""")
md("### 11.4 Decision traces (first steps of each learner)")
code("""
traces = pd.read_json(C.EVAL_AGENT_DIR / "decision_traces.jsonl", lines=True)
traces["mastery"] = traces["state"].apply(lambda s: s["mastery"])
traces["last_result"] = traces["state"].apply(lambda s: s["last_result"])
traces["wrong_in_a_row"] = traces["state"].apply(lambda s: s["wrong_in_a_row"])
display(traces[["learner", "topic", "mastery", "last_result", "wrong_in_a_row", "allowed", "action",
                "chosen_by", "reason"]].groupby("learner").head(8))
""")

# ------------------------------------------------------------------------------------------
md("""
---
## 12. Before and after the corrections
The first full run (saved unchanged in `eval/baseline_v1/`) showed these weaknesses:
- one right answer could jump from easy to hard;
- the generated difficulty was weak;
- explanations barely changed with the level;
- one feedback message praised a wrong answer;
- one explanation had no citation, and one invented a detail.

The table compares that run with this one, using the same inputs. Every number is read from the result files
(`scripts/compare_baseline.py`).
""")
code("""
try:
    _ = runpy.run_path(str(PROJECT_ROOT / "scripts" / "compare_baseline.py"), run_name="__main__")
except Exception:                       # print the error and let the next cells run
    import traceback; traceback.print_exc()
save_results()
display(pd.read_csv(PROJECT_ROOT / "eval" / "before_after.csv"))
""")
md("""
## 13. Limitations and conclusion
**What works.** The technical requirements are covered:
- advanced NLP: TF-IDF, BM25 and dense embeddings with FAISS were built and evaluated by Role A, and **BM25 is the active retriever**;
- a trained classifier;
- RAG with an open LLM;
- preprocessing and representation;
- evaluation at every level;
- a working app;
- an agent that decides and acts.

The submission is not complete yet: team names, the human rubric scores and the demo video are still to do (see the README).
A cell that ran without errors shows that the code works. It does not prove that the generated text is correct.

**Limitations (honest):**
- The active retriever (BM25 on 45-word chunks) is not the best configuration Role A measured (dense BGE was better);
  it was kept as delivered to keep chunk IDs stable.
- A small (1.5B) model sometimes writes weak distractors or breaks the JSON shape. Validation rejects these questions.
  But the blind solve and the difficulty judge use the same model, so the human rubric remains the final judge.
- The explanation checks (citation validity, word-overlap support, format) cannot detect every wrong statement.
- Two topics (Information extraction, Transformer anatomy) have too few pages to teach; the tutor uses 4 topics.
- Adaptation and agent results use **simulated** learners; no study with real students was done.
- The LLM needs a GPU, so the full demo runs in Google Colab, not on the team's laptops.

**Future work:** dense retrieval with longer chunks, a larger model on a GPU, spaced repetition, a small user study.
""")
md("### Appendix — Role A final data and artifact audit (copied unchanged)")
role_a_cells(34, 35)
md("""
### Save the results (Colab only)
Colab deletes `/content` when the session ends, so the Part B/C/agent results are zipped as
`NLP_Project6_results.zip`: into Google Drive if it is mounted, otherwise into `/content` (download it from the
Files panel). Part A's files are not included (they are unchanged).
**Also save this notebook** (File > Save) so its outputs stay in Drive.
""")
code("""
save_results()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "master_notebook.ipynb"
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
