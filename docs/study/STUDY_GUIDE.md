# Study Guide: Personalised Adaptive Learning Assistant

*Plain-language guide for all three students. In the discussion, **anyone can be asked about any part**, so read all of it.*

---

## 0. The project in 60 seconds

**What it does.** It is a tutor for our NLP course. The learner picks a topic, and then:

1. The system **finds** the right lecture slides (retrieval).
2. A **local AI model** explains the topic using only those slides.
3. It asks a **multiple-choice question** and checks that the question is good.
4. It **grades** the answer and gives **feedback**.
5. A **learner profile** remembers how well the learner does on each topic and picks the next **topic and difficulty**.
6. **Bonus:** a **tutor agent** chooses the next teaching action by itself and carries it out.

**Why it is not "just a chatbot":**
- we built our own search over the lectures
- we trained a classifier
- we run an open model ourselves (Hugging Face Transformers on a Colab GPU), with no paid API
- we validate every question
- we wrote our own adaptation rules and agent
- we measured everything

**One sentence for the examiner:** *"We built a RAG tutor on the NLP lectures. A learner model adapts the explanation level, question difficulty and topic to the student's performance, and an agent decides and executes the next learning action."*

---

## 1. The pipeline and who owns what

```
6 lecture PDFs -> clean text -> chunks -> indexes (TF-IDF, BM25, FAISS) + topic classifier     = Part A
topic/question -> retrieve(query, k, topic) -> top chunks                                       = Part A
chunks -> explanation / MCQ (Qwen2.5-1.5B, Colab GPU) -> validation -> grading + feedback      = Part B
answers -> LearnerProfile (mastery per topic) -> next topic + difficulty                         = Part B
TutorSession loop + Streamlit app + tests + notebook + README + agent (bonus)                    = Part C
```

### Folder map

| Folder or file | What is inside | Part |
|---|---|---|
| `config.py` | Part A settings (chunk variant 45_10, BM25, k=3, …) | A |
| `retrieval/` | preprocess, labeling, chunking, indexing, retriever, classifier, evaluation | A |
| `data/processed/`, `data/index/` | cleaned pages, chunks, indexes (TF-IDF, BM25, FAISS) | A |
| `models/best_topic_classifier/` | trained TF-IDF + Logistic Regression classifier | A |
| `bc_config.py` | Part B/C settings (model, thresholds, k=5 for the LLM, …) | B/C |
| `generation/` | `llm.py` (load and run the model), `context.py` (choose chunks), `validation.py`, `generator.py`, `prompts/` | B |
| `learner/` | `profile.py` (LearnerProfile), `simulate.py` (simulated learners) | B |
| `app/` | `tutor.py` (the core loop), `streamlit_app.py` (the web app) | C |
| `agent/` | `tutor_agent.py`, `prompts/decide.txt` | C (bonus) |
| `tests/` | fast tests (pytest) | C |
| `scripts/` | e2e tests, evaluations, rubric scoring, notebook builder | B/C |
| `eval/` | every result file (A's, `partB/`, `partC/`, `agent/`, `human/`) | all |
| `notebooks/master_notebook.ipynb` | the final notebook with outputs | C (all) |

---

## 2. Part A: knowledge base and retrieval

### 2.1 Data
- **6 lecture PDFs, 254 pages.** 241 pages were kept after cleaning, and **239 were approved** for the knowledge base. The 2 removed pages were GitHub-link slides.
- **Why the course lectures?** The idea is "course-specific explanations", so the tutor must teach *our* course.

### 2.2 Preprocessing (`retrieval/preprocess.py`)
1. **Two extractors per page** (PyMuPDF and pdfplumber). The cleaner text is kept, judged by fewer broken short lines and fewer strange characters.
2. **Repeated headers and footers are removed.** These are lines that appear on at least 40% of a lecture's pages, in the top or bottom 10% of the page.
3. **Page numbers are dropped, broken lines are joined, and slide titles are kept**, because titles are strong topic signals.
4. **Non-content pages are dropped** (title slides, tables of contents): 13 pages.
5. **A CNN diagram with no text** (lecture 2, page 38) got a hand-written description so its content is searchable.

**Why no stemming or stop-word removal for the main text?** Transformer embeddings and the LLM need natural sentences. BM25 and TF-IDF tokenise in their own way.

### 2.3 Topic labels (`retrieval/labeling.py`)
1. Weak labels were made from page ranges.
2. Every page was then **reviewed by hand** (`final_topic`, `include_in_kb`).
3. This gives 6 topics: Introduction to NLP, NLP pipeline, Text representation, Text classification, Information extraction (1 page), Transformer anatomy (2 pages).
4. The tutor teaches the **4 big topics**. The 2 tiny ones are too small to teach.

### 2.4 Chunking (`retrieval/chunking.py`)

| Variant | Rule | Chunks |
|---|---|---|
| 180_40 | 180-word window, 40-word overlap | 240 |
| **45_10 (active)** | 45-word window, 10-word overlap | 423 |
| slide | one slide per chunk, short slides merged | 166 |

- Chunks never cross a page, so every chunk has a **source file and page**, which is what lets us cite sources.
- **Overlap** keeps a sentence that is cut at a boundary in both chunks.
- **chunk_id** belongs to one variant. 45_10 is the active variant, and its IDs are what Part B stores as `source_chunk_id`.

### 2.5 Text representation and indexes (`retrieval/indexing.py`)
- **TF-IDF.** Each word is weighted by `tf × idf`, where `idf = log(N / df)`.
  - Rare words that are frequent in one chunk get high weight.
  - Scoring uses cosine similarity.
  - The variant here uses sublinear tf (`1 + log tf`).
- **BM25** (the active method) improves on TF-IDF:
  - The term-frequency effect **saturates** (parameter k1): the 10th "token" adds less than the 1st.
  - Long chunks are **penalised** (parameter b).
  - Score = Σ over query words of `idf(w) · tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len))`.
  - It works well on lecture terminology, where exact words matter.
- **Dense embeddings** (Sentence-BERT models):
  - `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, both 384 dimensions.
  - Each turns a sentence into a vector, so similar meanings get close vectors.
  - BGE queries get the prefix "Represent this sentence for searching relevant passages:".
- **FAISS `IndexFlatIP`.** The vectors are L2-normalised, so the **inner product equals cosine similarity**. "Flat" means exact search, which is enough for 423 chunks.

### 2.6 `retrieve(query, k=3, topic=None)` (`retrieval/retriever.py`)
- It returns a list of dicts: `chunk_id, source, page, topic, text, score`.
- The topic filter is applied **before** top-k, and it is case-insensitive.
- `k ≤ 0` or an unknown topic returns `[]`.
- `score` is a relevance score for ranking, **not a probability**.
- Important for B/C: the package's `__init__` exports a **stub** while `config.USE_STUB = True`. Parts B/C therefore import `retrieval.retriever` directly. We did not change Part A.

### 2.7 Topic classifier (`retrieval/classifier.py`)
- **Task:** given a chunk's text, predict its topic. It is trained on 237 chunks with 4 topics.
- **Baseline:** TF-IDF (1–2-grams) + Logistic Regression with balanced class weights.
- **Neural model:** DistilBERT fine-tuned for 3 epochs.
- **Validation:** `StratifiedGroupKFold`, 5 folds, grouped by (file, page), so chunks of the same page are never in both train and test (no leakage). TF-IDF+LogReg was run with 5 seeds.
- **Results:**
  - TF-IDF+LogReg: **accuracy 0.904, macro-F1 0.903**
  - DistilBERT: macro-F1 0.30
- **Why did DistilBERT lose?** 237 short texts and 3 epochs are far too little data to fine-tune a 66M-parameter model. A linear model on TF-IDF is strong on small data.
- **Confidence threshold 0.60:** 83% of predictions fall below it (`needs_review`). B/C use the **human-reviewed** `topic`, not `predicted_topic`.

### 2.8 Retrieval evaluation (`retrieval/evaluation.py`)
- **30 questions**, each with one gold page: 20 for tuning and 10 for test.
- Tuning and test pages are separated by gap pages, so neighbouring slides don't leak.
- The questions were auto-drafted and then **reviewed by hand** against the page text (the `verified` column).
- Evaluation is at **page level**: chunks from the same page count once.
- **12 configurations** were compared: 3 chunk variants × {TF-IDF, BM25, MiniLM, BGE}.

| Configuration | Test acc@3 | Test MRR |
|---|---|---|
| Dense BGE · 180_40 (best) | 1.00 | 0.933 |
| BM25 · 180_40 | 0.90 | 0.870 |
| **BM25 · 45_10 (active)** | 0.80 | 0.745 |
| TF-IDF · 45_10 (worst) | 0.70 | 0.593 |

- **Why keep BM25·45_10?** It was the delivered configuration and its chunk IDs are what B stores; the owner decided to keep Part A exactly as delivered. With only 10 test questions, one question changes accuracy by 0.10.

---

## 3. Part B: generation, grading and adaptation

### 3.1 The LLM (`generation/llm.py`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, an open-weight instruct model (decoder-only Transformer, 1.5 billion parameters).
- **How it runs:** we load it ourselves with **Hugging Face Transformers** (`AutoTokenizer`, `AutoModelForCausalLM`) in half precision (fp16) on a **Google Colab GPU**.
- **Why Colab?** Our 8 GB laptops could not run an LLM comfortably. Without a GPU the code refuses to load the model and shows a clear message.
- **Why this model?** It is free and small enough for a free T4 GPU, and it follows instructions and JSON well.
- **Why not an API?** The brief rejects projects that rely only on hosted LLM APIs.
- **How one call works:**
  1. The prompt is wrapped in the model's **chat template** (`apply_chat_template`).
  2. `generate()` writes at most 512 new tokens.
  3. We decode only the new tokens.
- **Settings:**
  - `temperature=0.3` with `seed=42` (`set_seed`), so outputs vary a little, stay focused and are reproducible.
  - `temperature=0` means greedy decoding. It is used for the checks and the agent's decisions.
- **JSON:** the 1.5B model often ignored "return JSON only" and wrote Markdown (we saw this in the first Colab run). So we **prefill** the answer: we write its start `{"question": "` ourselves, and the model must continue the JSON object. `parse_json` reads it; if that fails it repairs only two known breakages (single-quoted keys, a missing final `}`) and counts every repair. Pydantic then validates it, and a bad reply is retried. In V2, 86 % of replies were valid JSON + schema (V1: 71 %).
- **Comparison:** `Qwen/Qwen2.5-3B-Instruct` was run on the same 5 prompts (`eval/partB/generator_comparison.csv`). In V2, 3B accepted 5/5 on the first try and 1.5B 3/5, but 3B was 3× slower. The brief asked us to keep 1.5B; the comparison shows the small model is the main limit.
- **No fine-tuning.** Retrieval supplies the course knowledge, and there is no labelled training data.

### 3.2 Choosing context (`generation/context.py`)
- Chunks under **10 words** are dropped. 42 of the 423 chunks are only slide titles, like "NLP Tasks".
- The LLM receives **k = 5** chunks, because 45_10 chunks are short (about 32 words).
- **Explanations** use the topic name as the query, or the **missed question** when re-explaining.
- **Questions** rotate through the topic's chunks. They pick a "focus" chunk not used before, then retrieve its neighbours, so questions are not always about the same slide.

### 3.3 Prompts (`generation/prompts/*.txt`)
Prompts are kept in text files so they can be read and changed without touching the code.
- **explanation.txt** + **explanation_easy / medium / hard.txt:** the context comes first, then the task. "Use only the context", no headings or lists, at most 100 / 150 / 200 words.
  - easy = short and simple, with an "Everyday example" line
  - medium = key technical terms, with an "NLP example" line
  - hard = deeper reasoning, with a "Comparison" line and a "Limitation" line
  - The model is **not** asked to write citations: the program adds them (3.5).
- **question.txt** + **question_easy / medium / hard.txt:** one MCQ as JSON with the keys question, options, correct_index, source_chunk_id, explanation.
  - easy = recall a fact from the slides
  - medium = the question describes a concrete situation; the options are methods or steps named in the slides
  - hard = compare, explain why, or reason about a trade-off
- **verify_answer.txt** (blind solve), **difficulty_judge.txt** (logged only), **feedback_correct.txt** / **feedback_wrong.txt**.

### 3.4 Question validation (`generation/validation.py`)
A question is accepted only if it passes these checks, in this order. Otherwise it is regenerated, **up to 4 more times**.

| Check | How | Why |
|---|---|---|
| Format | Pydantic model `MCQ`: 4 different non-empty options, `correct_index` 0–3, `source_chunk_id` is one of the given chunks | the app and grading must never break |
| Source grounding | ≥ 50 % of the content words of the correct option appear in the context (5-letter prefix match, so "classification" ≈ "classifier") | the answer must come from the lecture |
| Answer correctness | **blind solve**: the model answers again from the context *without the key*; it must pick the same option and say the context answers it | catches many wrong keys and ambiguous questions (38 rejections in V2) |
| Difficulty (wording) | a keyword rule (`structure_level`): recall wording = easy, a situation ("a company wants…", "imagine…") = medium, compare / why / trade-off = hard. A mismatch is rejected and retried | the LLM judge was right on only 4/12 labelled questions, so it is only logged |

**Wording-only failure.** If every attempt fails and one attempt failed **only** the wording check, that otherwise valid question is shown and marked `difficulty_confirmed: False`. An invalid question (format, grounding, blind solve) is never shown.

**Limitations to admit:**
- The blind solve uses the same model, so it is a consistency check, not a proof. In V2, two accepted questions still had a wrong key.
- The wording rule is a keyword check. It shows the question *looks* like the level, not that it *is* harder. Only the human rubric can confirm difficulty.

### 3.5 Explanations: grounding by the program (`generation/validation.py::attribute`)
- The model writes the explanation. Then, **for every sentence**, the program finds the retrieved chunk with the biggest word overlap.
  - If at least 30 % of the sentence's words are in that chunk, it adds `[chunk N]`.
  - If no chunk supports the sentence, the sentence is **removed**.
- The result is checked: citations exist, cited chunks were retrieved, the level's format lines are present, and the length is within the limit.
- If more than a third of the sentences were unsupported, it tries again. The last try retrieves twice as many chunks. If nothing works, the app shows the **lecture text itself** (`fallback`) instead of an unchecked answer.
- **What this proves and what it does not:**
  - Citation validity is 100 % *by design*, because the program writes the citations.
  - Word overlap does not prove a sentence is true.
  - The honest signal is how much was removed: in V2, 24 of 90 generated sentences were not supported by the slides.

### 3.6 Grading and feedback (`generation/generator.py`)
- **Correctness is deterministic:** `correct = (choice == correct_index)`. The LLM never decides whether the learner was right.
- The message always starts with "✅ Correct!" or "❌ Not quite — the right answer is: …", so the grade is never hidden.
- The **LLM only writes the explanation part**, with separate prompts for right and wrong answers. The wrong-answer prompt asks what the mistake was and why the right answer is right.
- A word check (`feedback_contradicts`) catches praise after a wrong answer ("great job", "partially correct", "on the right track", …) or blame after a right one; then a fixed template is used. In V2: 0 of 36 final messages contradicted the grade, and the template was used 3 times.
- **Limit:** the feedback agrees with the answer key. If the key is wrong, the feedback repeats the mistake.

### 3.7 Learner profile (`learner/profile.py`)
- **mastery(topic)** = share of correct answers in the **last 5 answers** for that topic.
- **Rules (one level at a time):**
  - start at **easy**
  - **up one level** after 2 right in a row **and** mastery ≥ 0.6
  - **down one level** after 2 wrong in a row
  - **re-explain** after 2 wrong in a row, or after a wrong answer at easy
  - **mastered** after 2 right in a row at hard with mastery ≥ 0.75; then move to the next topic that is not mastered
- **Why 2 in a row?** One lucky guess on 4 options happens 25 % of the time; two in a row only about 6 %.
- **Why also mastery ≥ 0.6?** So a learner who is still mostly wrong (e.g. W W W R R) is not promoted.
- **Why one level at a time?** An easy → hard jump is impossible by construction. A test checks all 256 answer sequences of length 8.
- **Example:** R R → medium; R R R R → hard; then W W → back to medium and re-explain.
- **Adaptation happens in three places:**
  1. The **explanation level** follows the learner's level.
  2. The **question difficulty** follows the profile.
  3. The **feedback** explains the mistake, and a **focused re-explanation** of the missed question is triggered when the learner struggles.

### 3.8 Simulated learners (`learner/simulate.py`)
- **Four simulated learners** (not real people): always right, always wrong, 70% right, and improving (15% → 95%). Each answers 30 times through the real profile rules.
- **Result (V2):**
  - always wrong → stays on easy, 29 re-explanations
  - always right → E E M M H H on each topic, all 4 topics
  - **0 level jumps** for every learner (V1: 10)
- See `eval/partB/simulated_learners_summary.csv` and the plot.

---

## 4. Part C: app, integration, tests and notebook

### 4.1 Core loop (`app/tutor.py`, class `TutorSession`)
- `explain(topic, focus=None)` → retrieve + explanation at the learner's level.
- `ask(topic, difficulty=None)` → choose context + generate a validated question. If one context fails all 5 attempts it rotates to the next chunk.
- `answer(choice)` → grade + feedback, update the profile, and return `next_step`.
- The Streamlit app, the end-to-end tests, the notebook and the agent all use this one class, so the loop is written once.

### 4.2 Streamlit app (`app/streamlit_app.py`)
- **Run it with:** `streamlit run app/streamlit_app.py`.
- **What it shows:**
  - a topic selector, the current level, and **Explain** and **Ask me a question** buttons
  - a **Sources** box with file, page and chunk text
  - the question as radio buttons, Submit, then the feedback and the next step
  - automatic re-explanation when the learner struggles
  - a **sidebar** with a mastery bar per topic and a **Reset** button
  - **Tutor mode:** "Core loop" or "Tutor agent (bonus)"
- The profile lives in `st.session_state`. There is no database, which keeps it simple.

### 4.3 Tests
- `tests/test_core.py` and `tests/test_agent_rules.py`, run with `python -m pytest -q`. There are **73 fast tests** and they need no LLM. They cover:
  - the Part A contract, the topic filter and edge cases
  - question validation, the wording check and the JSON repair
  - every real prompt file formats without errors
  - sentence attribution for explanations
  - deterministic grading and the feedback contradiction check
  - the profile rules, including all 256 answer sequences of length 8
  - save/load
  - the agent's rules and every agent action
  - the agent evaluation recording a failed question instead of crashing
- `scripts/run_e2e.py` runs **7 scenarios** with the real retriever and LLM (V2: 6/7 passed):
  1. every topic gets a checked, cited explanation (**failed in V2**: 2 of 4 topics fell back to the lecture text)
  2. right answers raise the level one step at a time (E, E, M, M, then H)
  3. two wrong answers lower the level and trigger a focused re-explanation
  4. reset clears the profile
  5. bad model output gives a clear error, not a crash
  6. feedback never contradicts the grade
  7. the app starts
- `scripts/app_walkthrough.py` clicks through the real app with Streamlit's test tool (AppTest): Explain, Ask, a wrong answer, feedback, re-explanation and one agent turn. Result: 0 exceptions (`eval/partC/app_walkthrough.md`).

### 4.4 Master notebook
`scripts/make_master_notebook.py` builds `notebooks/master_notebook.ipynb`:
- Role A's sections are copied unchanged.
- Parts B and C, the evaluation and the agent are added around them.
- It is run top to bottom, so every output is saved.
- After the Colab run, the executed notebook (saved in the Drive of the Colab account that ran it) goes into `notebooks/`. **Do not run the builder again**, because it would overwrite the outputs.

---

## 5. Bonus: the tutor agent (`agent/tutor_agent.py`)

**Idea.** The core loop is a fixed sequence. The agent instead *decides* what to do next **and does it**.

**Loop** (`run_until_question`):
1. **Observe** the state: topic, mastery, level, last result, wrong answers in a row, explained before?, mastered?, all mastered?
2. **Rules** compute the **allowed actions**:
   - 1 wrong answer → REEXPLAIN_FOCUSED, ASK_EASIER (only above easy) or ASK_QUESTION
   - **2+ wrong in a row → must re-teach:** RETRIEVE_MORE_AND_EXPLAIN or REEXPLAIN_FOCUSED (no more questions until re-taught)
   - new topic → EXPLAIN or ASK_QUESTION
   - The order matters: the wrong-answer rules are checked **before** the "new topic" rule. In our first Colab run the agent asked a question before explaining, the learner failed twice, and because the topic still counted as "not explained", the re-teach rule never fired. We fixed the order and added a test.
   - right answer → ASK_QUESTION or EXPLAIN; **ASK_HARDER only when one more right answer would raise the level anyway** (so the agent cannot skip the profile)
   - topic mastered → NEXT_TOPIC or ASK_QUESTION
   - just explained → must ASK (ASK_EASIER allowed above easy)
   - all mastered → FINISH
3. **Decide:** the LLM gets the state **as plain sentences** and the allowed actions, and returns `{"action", "reason"}`. An action outside the allowed list falls back to the **first allowed action** (logged as "fallback"). If the reason states the opposite of the real state (e.g. "answered correctly" after a wrong answer), the action is kept but the reason is replaced by the rule's reason. This check is simple and misses some contradictions (V2: 1 replaced, 3 missed).
4. **Act:** it executes the real tool:
   - explain
   - focused re-explain
   - retrieve **twice as many** chunks and explain simply
   - generate a question at the same, lower or higher level
   - switch to the **weakest** unmastered topic and explain it
5. It repeats until a question is waiting for the learner. Then `receive_answer(choice)` grades it and updates the profile.

**Why mechanism C (LLM choice inside rule guard-rails)?**
- Pure rules are predictable but are just "fixed logic".
- A pure LLM choice from a 1.5B model is unreliable.
- The rules guarantee **safe** choices (a struggling learner is always re-taught), the LLM makes the **real choice** among the good options, and the fallback guarantees the demo never breaks.

**Evaluation** (`scripts/eval_agent.py`):
- 2 simulated learners (30% and 90% right) each answer 6 real questions.
- The baseline is the core loop replayed on the same right/wrong sequence.
- **Reported:**
  - the share of real choices where the LLM picked a valid action
  - fallbacks
  - action counts
  - teaching actions and re-explanations per learner
  - harder/easier questions and topic switches
  - the decision traces with reasons

---

## 6. Evaluation metrics: definitions you must know

| Metric | Formula / meaning | Where |
|---|---|---|
| accuracy@k | share of questions whose gold page is in the top k results | A |
| recall@k | share of gold pages found in the top k. With one gold page per question it equals accuracy@k | A |
| MRR | mean of 1 / (rank of the first gold page). Rank 1 → 1, rank 2 → 0.5, not found → 0 | A |
| accuracy | correct predictions / all predictions | A classifier |
| precision / recall / F1 | per class: precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R) | A classifier |
| macro-F1 | average F1 over classes, each class counted equally (fair when classes are unbalanced) | A classifier |
| confusion matrix | rows = true class, columns = predicted class | A classifier |
| JSON parsed / JSON + schema valid | model replies that could be read as JSON, and that also passed the schema / all replies | B |
| acceptance rate | questions that passed all checks (with retries) / questions requested | B |
| grounding score | share of the correct option's content words found in the context | B |
| blind-solve agreement | the model, without the key, picks the same answer | B |
| difficulty agreement | the judge's (or the wording rule's) level = requested level. The judge is checked against 12 author-labelled questions first | B |
| sentences removed as unsupported | generated explanation sentences with no supporting chunk / all generated sentences | B |
| feedback contradiction rate | final feedback messages that praise a wrong answer or blame a right one / all messages | B |
| level jumps | consecutive questions on one topic that skip a level (easy → hard) | B |
| citation validity | cited `[chunk N]` that really were in the context / all citations (100 % by design in V2) | B |
| rubric mean (1–5) | human scores: grounded, correct key, clear, right difficulty | B (human) |
| Cohen's kappa (quadratic weighted) | agreement between the 2 raters corrected for chance; 1 = perfect, 0 = chance. Weighted: a 4-vs-5 disagreement counts less than 1-vs-5 | B (human) |
| simulated-learner table | difficulty and topic per step for 4 learner types | B |
| e2e pass rate | scenarios passed / scenarios | C |
| LLM valid-choice rate | agent decisions where the LLM chose an allowed action / decisions with a real choice | agent |

---

## 7. Likely discussion questions, with short answers

**General**
1. *What is RAG and why use it?* Retrieve relevant lecture text first, then generate from it. The model answers from *our course*, not from its memory, and we can show the source page.
2. *Why is this not a basic chatbot?* Own retrieval and indexes, a trained classifier, local open model, validated question generation, deterministic grading, a learner model, an agent, and measured results.
3. *Where is the "advanced NLP technique"?* Transformer embeddings (MiniLM/BGE) with FAISS, a fine-tuned DistilBERT compared with TF-IDF+LogReg, RAG with a Transformer LLM, and an LLM agent.

**Part A**

4. *Why compare two PDF extractors?* Slides extract badly. We kept the cleaner output per page, judged by short-line rate and strange characters.
5. *What is chunk overlap for?* So a sentence cut at a chunk border still appears whole in one chunk.
6. *TF-IDF vs BM25?* BM25 saturates term frequency and normalises for length, so it ranks better.
7. *Why normalise vectors before FAISS inner product?* For unit vectors, inner product = cosine similarity.
8. *Why is the active retriever not the best one?* BGE·180_40 scored best (MRR 0.93), but the delivered pinned configuration BM25·45_10 was kept unchanged to preserve chunk IDs. It still finds the gold page in the top 5 for all 10 test questions. With 10 test questions the differences are uncertain.
9. *Why GroupKFold by page?* Chunks of one page are nearly identical. Splitting them across train and test would leak and inflate scores.
10. *Why did DistilBERT score so low?* 237 short examples and 3 epochs is too little to fine-tune; linear TF-IDF models are strong on small data.
11. *What is macro-F1 and why not plain accuracy?* It averages F1 over classes equally, so a large class cannot hide a weak small class.

**Part B**

12. *Which LLM, and why?* Qwen2.5-1.5B-Instruct with Hugging Face Transformers on a Colab GPU. It is open, free, fits a free T4 GPU and follows JSON. We compared it with Qwen2.5-3B-Instruct.
13. *How do you stop hallucination?* "Use ONLY the context" prompts, retrieval of real slides, the grounding check, the blind solve, source citations, and human checks.
14. *How do you guarantee valid JSON?* We cannot guarantee it, we make it likely and check it. We start the answer with `{"question": "` (prefill), repair two known small breakages, Pydantic validates the fields, and a bad reply is retried up to 4 times. V2: 86 % of replies valid.
15. *How is a question checked for correctness?* The blind solve: the model re-answers without the key and must agree. It is the same model, so it is only a consistency check: in V2, 2 of 18 accepted questions still had a wrong key. Humans must rate them.
16. *Why multiple choice?* Grading is deterministic and fair, with no unreliable free-text grading.
17. *How does difficulty work?* It is defined in the prompt (recall / situation / compare), and a keyword rule rejects wording that does not fit. An LLM judge is only logged because it scored 4/12 on questions we labelled. Whether hard is really harder needs the human rubric.
18. *How is the learner modelled?* Mastery = share correct in the last 5 answers per topic. The level moves one step: up after 2 right in a row with mastery ≥ 0.6, down after 2 wrong in a row. Mastered = 2 right in a row at hard with mastery ≥ 0.75.
19. *Where exactly does the system adapt?* Explanation level, question difficulty, feedback style, focused re-explanation after mistakes, and topic order.
20. *How do you prove it adapts?* Simulated learners: the always-wrong learner stays easy with re-explanations, while the strong learner goes hard and moves through topics. The e2e scenarios 2 and 3 show the same.
21. *Why no fine-tuning of the LLM?* Retrieval already supplies course knowledge, we have no labelled training set, and the brief accepts RAG + LLM.

**Part C**

22. *How do the parts connect?* Through the shared contract. `TutorSession` calls `retrieve` → `generate_explanation` / `generate_question` → `grade_answer` → `LearnerProfile`.
23. *How did you test it?* 73 fast pytest tests and 7 end-to-end scenarios with the real model (6/7 passed in V2), plus an app walkthrough.
24. *What happens if the model returns garbage?* Validation rejects it and retries. If all tries fail, the app shows an error and does not crash (scenario 5).
25. *How do I run it from scratch?* Follow the README: put the project zip in Google Drive, open `master_notebook.ipynb` in Colab with a T4 GPU, and Run all. The app runs from `colab_run_app.ipynb`. The fast tests run on any laptop with `python -m pytest -q`.

**Agent**

26. *What makes it "agentic"?* It observes the state, plans, chooses among tools, executes several steps (e.g. retrieve more → explain → ask), and logs its reasons.
27. *Why not let the LLM choose freely?* A small 1.5B model can choose badly. The rules keep only pedagogically safe actions, and the fallback keeps the system working.
28. *How did you evaluate the agent?* Valid-choice rate, fallback count, action distribution and decision traces for two different simulated learners, compared with the core loop on the same answers.
29. *What is the difference from the core loop?* The core loop only asks and re-explains when the rule says so. The agent can fetch more material, ask easier or harder questions, or move on, depending on the learner.

**Limitations**

30. *What would you improve?* Dense retrieval with longer chunks, a bigger model (e.g. 7B) on a larger GPU, a real user study, and spaced repetition.
31. *In the demo video, two questions on the same idea have different keys, and one key is plainly wrong. Why?* These are **wrong or ambiguous keys** in generated questions: see the next section.

### 7.1 Discussion note: the question keys in the demo video

**What happened (live app, 18 Dec 2026).** All of these questions ask, in almost the same words, for "the process of converting words into numerical vectors based on their contextual usage":

- Questions 1 and 2 (easy, core mode): the key was **Distributional Representation** (feedback source: *4 Text Representation.pdf*, page 19). Both were answered with that option and graded correct.
- Question 4 (medium, core mode): the options were One-hot encoding, Bag-of-words model, Sparse vector representation and Auto-encoders, and the key was **One-hot encoding**. That key is **wrong**: one-hot vectors do not use context at all. None of the four options is right, so the learner had no correct choice. The video says so in its caption.
- The first question in agent mode had the options Distributed Representation, Embedding, Auto-encoding and Reconstruction, and its key was **Distributed Representation**. With "Distributional" missing, this key is defensible, but it is not consistent with questions 1 and 2. The learner's answer, "Reconstruction", was wrong either way.

**Why the checks did not stop it:**

- The blind solve (`generation/validation.py`) only checks that the model, without the key, picks **the same option as the key**. It does **not** check that the key is really right, or that **no other option is also correct**.
- Each question is checked on its own, so nothing compares two questions with each other.
- The same small model (Qwen2.5-1.5B) writes and solves the question, so it can be consistently wrong or vague.

**The terms in the lecture:**

- *distributional* representation: high-dimensional vectors from the contexts a word appears in (co-occurrence);
- *distributed* representation: compact, dense vectors;
- *embedding*: the mapping from the first space to the second.

By the lecture's definitions, "Distributional Representation" is the best answer, "Distributed Representation" is close, and in everyday use "embedding" is also a fair answer. So these questions are ambiguous. The One-hot key is simply wrong.

**How big the problem is.** Our own reading of the 18 accepted evaluation questions found **2 wrong keys** (#6, #18) and **4 ambiguous** questions (#3, #5, #8, #11). See `docs/FINAL_REPORT.md`, section 7.

**How we would fix it (not done; no new features at this stage):**

- ask the model a second question: "Is any other option also correct?", and reject the question if the answer is yes;
- check that distractors do not overlap with the key;
- use a bigger model;
- have two humans rate the questions (`eval/human/rubric_sheet.csv`).

---

## 8. Our real results (V2, Colab T4, 18 Dec 2026), and how to explain them

Say the numbers as they are. Do not round them up. V1 numbers (17 Dec) are in brackets; the full table is `eval/before_after.md`.

| What | V2 number (V1) | What it means in one sentence |
|---|---|---|
| Questions accepted | 18 / 24 = **0.75** (0.83) | Stricter checks reject more; 15 of the 18 also passed the wording check. Only 4 of 24 passed on the first try (8). |
| Why questions were rejected | 38 wrong key, 10 not grounded, 8 format, 8 wording, 4 JSON | The blind solve catches many wrong keys, but not all of them. |
| JSON + schema valid replies | 86 % (71 %) | Prefill + small repair helped. |
| Difficulty | **not verified** | The LLM judge is unreliable (4/12 on labelled questions); the wording rule is the gate itself. Human rubric needed. |
| Explanation grounding | 24 of 90 sentences removed | The model often writes things the slides do not say; the program removes them and cites the rest. |
| Explanation length | easy 90 · medium 119 · hard 155 (194 / 198 / 215) | Levels now really differ in length. Only 5/12 kept all the level format lines. |
| Feedback | 0 / 36 contradict the grade | Agrees with the key; template used 3 times. |
| Level jumps (simulated learners) | **0** (10) | Progression is one step at a time. |
| End-to-end | 6 / 7 (6 / 6) | Scenario 1 is stricter now and fails: 2 of 4 topics got the lecture-text fallback. |
| Tests | 73 (29) | More rules, more tests. |
| Agent | 13/13 valid choices | 4 of 8 actions used live; 1 contradicting reason replaced, 3 missed; one hard → easy drop. |
| 1.5B vs 3B | 3/5 vs **5/5** accepted · 19 s vs 59 s | 3B is clearly better but 3× slower; we kept 1.5B as the brief asked. |

**Problems we saw and must admit:**
- **Accepted is not correct.** Our own spot-check found 2 wrong keys among the 18 accepted questions (#6 "stemming" for abbreviations; #18 "character-based" for long texts), and the feedback then praised the wrong answer.
- **Some questions are ambiguous** (4 of 18 in our reading). The demo video shows a wrong key ("One-hot encoding" for contextual usage) and two different keys for the same idea (Distributional vs Distributed Representation): see question 31 above.
- Some accepted explanations end with an empty "Limitation:" line, or have an empty numbered item where a sentence was removed.
- The agent's reason sometimes says "twice in a row" after one wrong answer.
- Lower acceptance means about 1 in 4 requests ends with "please try again".

What still holds: grading is never done by the LLM, invalid questions are never shown, the level never jumps, and the agent can only pick allowed actions.

31. *Does difficulty control work?* Partly. The learner path changes correctly (0 jumps), and question wording now differs by level. But our automatic judge is unreliable and the wording rule only checks the surface, so we do not claim hard questions are really harder until the human rubric is done.
32. *Why not use 3B?* In V2 it did better (5/5 vs 3/5 accepted) but was 3× slower, and the brief fixed the generator to 1.5B. It is the first thing we would change.
33. *Why did acceptance go down from V1 to V2?* We added checks (wording) and kept the old ones, so more bad questions are rejected. We did not relax any check to raise the number.

