"""Fast tests (no LLM needed). Run from the project folder:  python -m pytest -q"""
import pytest

import bc_config as C
from generation import generator
from generation.context import learning_topics, retrieve, list_topics, useful
from generation.validation import check_format, grounding_score, MCQ
from learner.profile import LearnerProfile

FIELDS = {"chunk_id": int, "source": str, "page": int, "topic": str, "text": str, "score": float}


# ---------- Part A contract, as Part B/C use it -------------------------------------
def test_retrieve_contract_fields_and_types():
    results = retrieve("What is TF-IDF?", k=3)
    assert len(results) == 3
    for r in results:
        assert set(r) == set(FIELDS)
        for key, kind in FIELDS.items():
            assert isinstance(r[key], kind)


@pytest.mark.parametrize("topic", C.LEARNING_TOPICS)
def test_topic_filter_returns_only_that_topic(topic):
    results = retrieve("definition", k=5, topic=topic)
    assert results and all(r["topic"] == topic for r in results)


def test_edge_cases():
    assert retrieve("x", k=0) == []
    assert retrieve("x", k=3, topic="No such topic") == []


def test_learning_topics_are_real_part_a_topics():
    assert set(learning_topics()) <= set(list_topics())
    assert len(learning_topics()) == 4


def test_short_chunks_are_removed():
    chunks = [{"text": "NLP Tasks"}, {"text": " ".join(["word"] * 12)}]
    assert len(useful(chunks)) == 1


# ---------- question validation --------------------------------------------------
CHUNKS = [{"chunk_id": 7, "source": "s.pdf", "page": 1, "topic": "T",
           "text": "TF-IDF weights a term by its frequency in a document and its rarity across documents."}]
GOOD = {"question": "What does TF-IDF weight a term by?",
        "options": ["Frequency in a document and rarity across documents", "Its length",
                    "Its position", "Its part of speech"],
        "correct_index": 0, "explanation": "See the slide.", "source_chunk_id": 7}


def test_valid_question_passes_format():
    assert isinstance(check_format(GOOD, CHUNKS), MCQ)


@pytest.mark.parametrize("change", [
    {"options": ["a", "b", "c"]},                 # 3 options
    {"options": ["a", "a", "b", "c"]},            # duplicates
    {"correct_index": 4},                         # out of range
    {"source_chunk_id": 99},                      # not a given chunk
])
def test_invalid_questions_are_rejected(change):
    with pytest.raises(ValueError):
        check_format({**GOOD, **change}, CHUNKS)


def test_grounding_score():
    q = check_format(GOOD, CHUNKS)
    assert grounding_score(q, CHUNKS) == 1.0
    bad = check_format({**GOOD, "correct_index": 3}, CHUNKS)   # "Its part of speech" is not in the text
    assert grounding_score(bad, CHUNKS) < C.MIN_GROUNDING


# ---------- grading (deterministic) ------------------------------------------------
def test_grading_is_deterministic(monkeypatch):
    def no_llm(*a, **k):
        raise RuntimeError("LLM off")
    monkeypatch.setattr(generator, "ask_llm", no_llm)       # fall back to the fixed template
    question = {**GOOD, "difficulty": "easy", "source": "s.pdf", "page": 1}
    assert generator.grade_answer(question, 0)["correct"] is True
    wrong = generator.grade_answer(question, 2)
    assert wrong["correct"] is False and "right answer" in wrong["feedback"]


def test_feedback_never_contradicts_the_grade(monkeypatch):
    question = {**GOOD, "difficulty": "easy", "source": "s.pdf", "page": 1}
    monkeypatch.setattr(generator, "ask_llm", lambda *a, **k: "Mostly correct, keep up the good work!")
    wrong = generator.grade_answer(question, 2)
    assert "keep up" not in wrong["feedback"] and wrong["feedback_source"].startswith("template")
    monkeypatch.setattr(generator, "ask_llm", lambda *a, **k: "Unfortunately this is incorrect.")
    right = generator.grade_answer(question, 0)
    assert right["correct"] and "incorrect" not in right["feedback"]
    monkeypatch.setattr(generator, "ask_llm", lambda *a, **k: "TF-IDF uses frequency and rarity.")
    assert generator.grade_answer(question, 0)["feedback_source"] == "llm"


# ---------- explanation checks (FIX-03, FIX-05) --------------------------------------
from generation.validation import check_explanation, feedback_contradicts

E_CHUNKS = [{"chunk_id": 6, "source": "s.pdf", "page": 1, "topic": "T",
             "text": "Natural language processing helps computers understand human language"},
            {"chunk_id": 7, "source": "s.pdf", "page": 2, "topic": "T",
             "text": "Email platforms use NLP for spam filters and classification"}]


def test_good_easy_explanation_passes():
    text = ("NLP helps computers understand human language [chunk 6]. Email uses it for spam filters [chunk 7].\n"
            "Everyday example: your phone suggests the next word.")
    problems, report = check_explanation(text, E_CHUNKS, "easy")
    assert problems == [] and report["valid_citations"] == 2


@pytest.mark.parametrize("text,expected", [
    ("NLP helps computers understand language.\nEveryday example: phones.", "no citation"),
    ("NLP helps computers understand human language [chunk 99].\nEveryday example: x.", "not retrieved"),
    ("A graph with an x-axis for meaning and a y-axis for frequency [chunk 6].\nEveryday example: x.",
     "not supported"),
    ("NLP helps computers understand human language [chunk 6].", "missing format"),
])
def test_bad_explanations_are_rejected(text, expected):
    problems, _ = check_explanation(text, E_CHUNKS, "easy")
    assert any(expected in p for p in problems)


def test_explanation_falls_back_to_lecture_text(monkeypatch):
    monkeypatch.setattr(generator, "context_for_explanation", lambda topic, query=None, k=None: E_CHUNKS)
    monkeypatch.setattr(generator, "ask_llm", lambda *a, **k: "Made-up text without any source.")
    e = generator.explain_validated("T", "easy")
    assert e["status"] == "fallback" and e["attempts"] == 3 and "[chunk 6]" in e["text"]


from generation.validation import attribute


def test_program_cites_supported_sentences_and_removes_invented_ones():
    raw = ("### Explanation\nNatural language processing helps computers understand human language. "
           "A graph shows meaning on the x-axis and frequency on the y-axis.\n"
           "**Everyday example:** your phone suggests the next word.")
    text, rep = attribute(raw, E_CHUNKS)
    assert "understand human language [chunk 6]." in text
    assert "x-axis" not in text and rep["unsupported_removed"] == 1
    assert "Everyday example: your phone" in text          # the learner's example line is kept, uncited
    assert check_explanation(text, E_CHUNKS, "easy")[0] == []


def test_format_lines_accept_markdown_and_plural():
    text = ("Natural language processing helps computers understand human language [chunk 6].\n"
            "### Comparison\nEmail platforms use NLP for spam filters [chunk 7].\n### Limitations\nNone given.")
    assert not any("format" in p for p in check_explanation(text, E_CHUNKS, "hard")[0])


def test_explanation_accepted_when_sentences_are_supported(monkeypatch):
    monkeypatch.setattr(generator, "context_for_explanation", lambda topic, query=None, k=None: E_CHUNKS)
    monkeypatch.setattr(generator, "ask_llm", lambda *a, **k: (
        "Natural language processing helps computers understand human language. "
        "Email platforms use NLP for spam filters.\nEveryday example: a phone keyboard."))
    e = generator.explain_validated("T", "easy")
    assert e["status"] == "accepted" and e["attempts"] == 1 and {c["chunk_id"] for c in e["cited"]} == {6, 7}


def test_feedback_contradiction_rule():
    assert feedback_contradicts("Not quite, but keep up the good work!", correct=False)
    assert not feedback_contradicts("The correct answer is X because the slide says so.", correct=False)
    assert feedback_contradicts("That is wrong.", correct=True)


# ---------- learner profile rules (FIX-01: one step at a time) ----------------------
T0 = C.LEARNING_TOPICS[0]


def levels_for(answers):
    """Level shown BEFORE each answer, then the level after the last answer."""
    p, seen = LearnerProfile(C.LEARNING_TOPICS), []
    for a in answers:
        seen.append(p.difficulty(T0))
        p.update(T0, a)
    return seen + [p.difficulty(T0)], p


def test_one_right_answer_does_not_jump():
    seen, p = levels_for([True])
    assert seen == ["easy", "easy"] and p.mastery(T0) == 1.0       # 1/1 = 100% but still easy


def test_right_answers_climb_one_step_at_a_time():
    seen, p = levels_for([True] * 6)
    assert seen == ["easy", "easy", "medium", "medium", "hard", "hard", "hard"]
    assert p.is_mastered(T0) and p.next_step()["topic"] == C.LEARNING_TOPICS[1]
    assert p.next_step()["difficulty"] == "easy"                    # a new topic starts at easy


def test_two_wrong_in_a_row_go_down_one_level_and_reexplain():
    seen, p = levels_for([True, True, False, False])
    assert seen[-1] == "easy" and p.next_step()["reexplain"] is True
    seen, p = levels_for([True, True, True, True, False, False])     # hard -> medium, not to easy
    assert seen[-3] == "hard" and seen[-1] == "medium" and p.next_step()["reexplain"] is True


def test_repeated_wrong_answers_stay_easy_and_reexplain():
    seen, p = levels_for([False] * 5)
    assert set(seen) == {"easy"} and p.next_step()["reexplain"] is True


def test_improving_learner_needs_mastery_before_going_up():
    seen, _ = levels_for([False, False, True, True])   # 2 right in a row, but mastery 0.5 < 0.6
    assert seen[-1] == "easy"
    seen, _ = levels_for([False, False, True, True, True])   # mastery 0.6 -> medium
    assert seen[-1] == "medium"


def test_no_rule_ever_skips_a_level_or_breaks_consistency():
    import itertools
    for answers in itertools.product([True, False], repeat=8):     # all 256 answer sequences
        seen, p = levels_for(list(answers))
        idx = [["easy", "medium", "hard"].index(x) for x in seen]
        assert all(abs(a - b) <= 1 for a, b in zip(idx, idx[1:]))  # never easy -> hard
        assert "hard" not in seen[:4]                               # needs >= 4 answers to reach hard
        if p.is_mastered(T0):
            assert p.difficulty(T0) == "hard" and p.mastery(T0) >= C.MASTERED_FROM


def test_would_level_up():
    _, p = levels_for([True])
    assert not p.would_level_up(T0)            # never after only one answer
    _, p = levels_for([False, True])
    assert p.would_level_up(T0)                # [F, T, T] -> mastery 0.67 and 2 in a row -> medium


def test_profile_save_and_load(tmp_path):
    p = LearnerProfile(C.LEARNING_TOPICS)
    p.update(C.LEARNING_TOPICS[1], True)
    p.save(tmp_path / "p.json")
    assert LearnerProfile.load(tmp_path / "p.json").to_dict() == p.to_dict()


# ---------- LLM layer: reading JSON from a small model's text (no model needed) ----------
def test_ask_llm_json_reads_fenced_json(monkeypatch):
    import generation.llm as L
    monkeypatch.setattr(L, "ask_llm", lambda *a, **k: 'Sure!\n```json\n{"action": "EXPLAIN", "reason": "new topic"}\n```')
    assert L.ask_llm_json("x") == {"action": "EXPLAIN", "reason": "new topic"}


def test_ask_llm_json_rejects_text(monkeypatch):
    import generation.llm as L
    monkeypatch.setattr(L, "ask_llm", lambda *a, **k: "I cannot answer that.")
    with pytest.raises(ValueError):
        L.ask_llm_json("x")


# ---------- difficulty wording check (FIX-02) -----------------------------------------
from generation.validation import structure_level


@pytest.mark.parametrize("question,level", [
    ("What is tokenization?", "easy"),
    ("A spam filter must sort emails. Which technique from the lecture fits best?", "medium"),
    ("Given the sentence 'NLP is fun', what does a tokenizer produce?", "medium"),
    ("Why is TF-IDF preferred over raw counts for search?", "hard"),
    ("What is the main limitation of bag-of-words compared with embeddings?", "hard"),
])
def test_structure_level(question, level):
    assert structure_level(question) == level


def test_wrong_wording_is_rejected_before_the_llm_judge(monkeypatch):
    from generation import validation
    monkeypatch.setattr(validation, "blind_solve", lambda q, chunks, model=None: {"answerable": True, "answer_index": 0})
    monkeypatch.setattr(validation, "judge_difficulty", lambda *a, **k: pytest.fail("judge must not decide"))
    with pytest.raises(validation.DifficultyMismatch):
        validation.validate(GOOD, CHUNKS, difficulty="hard")


# ---------- JSON repair (FIX-06) --------------------------------------------------------
from generation.llm import parse_json

SINGLE_QUOTED_KEY = """{"question": "How can we extract hashtags?",
"options": ["Regular expression matching", "Lexicon-based sentiment analysis", "WordNet synonyms", "Synonym-hyponym meronymy"],
"correct_index": 0,
"source_chunk_id": 42,
'explanation': "Regular expressions can extract hashtags from a piece of text."}"""
NO_CLOSING_BRACE = """{"question": "Which method is more suitable for extracting email addresses?",
"options": ["spaCy's rule-based matching", "Stanford NLP's TokensRegex", "pytesseract", "part-of-speech tagging"],
"correct_index": 3,
"source_chunk_id": 126,
"explanation": "Rule-based matching uses predefined patterns."
"""


@pytest.mark.parametrize("text", [SINGLE_QUOTED_KEY, NO_CLOSING_BRACE])
def test_json_repair_on_real_model_mistakes(text):
    data = parse_json(text)
    assert set(data) == {"question", "options", "correct_index", "source_chunk_id", "explanation"}


def test_json_repair_does_not_invent_content():
    assert parse_json("no json here") is None
    data = parse_json('{"question": "q"')
    assert data == {"question": "q"}


# ---------- every real prompt file can be filled in ---------------------------------------
def test_real_prompts_format_without_errors():
    from generation.generator import question_prompt, generate_explanation
    for level in C.DIFFICULTIES:
        prompt = question_prompt(CHUNKS, level, avoid=["an earlier question?"])
        assert '"source_chunk_id": 7' in prompt and "{" not in prompt.split("Return JSON")[0].replace("{level", "")
    captured = []
    import generation.generator as g
    original = g.ask_llm
    g.ask_llm = lambda prompt, **k: captured.append(prompt) or "Text."
    try:
        for level in C.DIFFICULTIES:
            generate_explanation(CHUNKS, level, focus="a missed question?")
    finally:
        g.ask_llm = original
    assert len(captured) == 3 and all("{" not in p for p in captured)


def test_valid_question_with_wrong_wording_is_served_but_marked(monkeypatch):
    from generation import validation
    monkeypatch.setattr(generator, "ask_llm_json", lambda *a, **k: dict(GOOD))
    monkeypatch.setattr(validation, "blind_solve", lambda q, chunks, model=None: {"answerable": True, "answer_index": 0})
    monkeypatch.setattr(generator, "judge_difficulty", lambda *a, **k: "easy")
    q = generator.generate_question(CHUNKS, "hard")              # GOOD is a recall question
    assert q["checks"]["difficulty_confirmed"] is False and q["attempts"] == C.MAX_RETRIES + 1


def test_invalid_question_is_never_served(monkeypatch):
    bad = {**GOOD, "options": ["a", "b", "c"]}
    monkeypatch.setattr(generator, "ask_llm_json", lambda *a, **k: dict(bad))
    with pytest.raises(generator.QuestionGenerationError):
        generator.generate_question(CHUNKS, "easy")
