"""Checks that a generated multiple-choice question is usable.

1. Format     : Pydantic schema - 4 different options, correct_index 0-3, real source chunk id.
2. Grounding  : the words of the correct option appear in the lecture context.
3. Correctness: the model answers the question again WITHOUT seeing the key ("blind solve");
                it must pick the same option and say the context answers it.
4. Difficulty : a separate judge prompt labels easy/medium/hard; the label must match the
                requested level (FIX-02). The judge is the same small model, so it is a filter,
                not proof - the human rubric is the independent check.

Also here (FIX-03/04/05):
- check_explanation: citations exist, are real retrieved chunks, and the cited chunk shares
  enough words with the sentence that cites it; the level's format lines are present; length.
- feedback_contradicts: the feedback text must not say the opposite of the grading result.
"""
import re

from pydantic import BaseModel, field_validator

import bc_config as C
from generation.context import format_context
from generation.llm import ask_llm_json, load_prompt

STOPWORDS = set("""a an the of to in on for and or is are was were be been it its this that these those
with as by from at into than then so such can could may might will would should do does did not no
which what when where who whom how why all any each other some most more very also only about over""".split())


class MCQ(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str
    source_chunk_id: int

    @field_validator("options")
    @classmethod
    def four_different_options(cls, options):
        cleaned = [re.sub(r"^\s*[A-Da-d][\).:]\s+", "", o).strip() for o in options]
        if len(cleaned) != 4 or any(not o for o in cleaned):
            raise ValueError("need exactly 4 non-empty options")
        if len({o.lower() for o in cleaned}) != 4:
            raise ValueError("options must be different")
        return cleaned

    @field_validator("correct_index")
    @classmethod
    def index_in_range(cls, value):
        if not 0 <= value <= 3:
            raise ValueError("correct_index must be 0-3")
        return value


def check_format(raw: dict, chunks) -> MCQ:
    """Raises ValueError if the JSON does not follow the contract."""
    try:
        q = MCQ(**raw)
    except Exception as error:
        details = getattr(error, "errors", lambda: [])()
        where = "; ".join(f"{'.'.join(map(str, d['loc']))}: {d['msg']}" for d in details) or str(error)
        raise ValueError(f"format: {where}"[:200]) from error
    if q.source_chunk_id not in {c["chunk_id"] for c in chunks}:
        raise ValueError("format: source_chunk_id is not one of the given chunks")
    return q


def content_words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


def grounding_score(q: MCQ, chunks) -> float:
    """Share of content words of the correct option that appear in the context (prefix match)."""
    words = content_words(q.options[q.correct_index])
    if not words:
        return 0.0
    context_words = set(content_words(" ".join(c["text"] for c in chunks)))
    stems = {w[:5] for w in context_words}
    found = sum(1 for w in words if w in context_words or w[:5] in stems)
    return round(found / len(words), 2)


def options_block(options):
    return "\n".join(f"{i}. {o}" for i, o in enumerate(options))


def blind_solve(q: MCQ, chunks, model=None) -> dict:
    """The model answers its own question from the context, without the answer key."""
    prompt = load_prompt("verify_answer.txt").format(
        context=format_context(chunks), question=q.question, options=options_block(q.options))
    data = ask_llm_json(prompt, model=model, temperature=0.0)
    answer = data.get("answer_index")
    return {"answer_index": answer if isinstance(answer, int) else -1,
            "answerable": bool(data.get("answerable", False))}


def judge_difficulty(question: dict, model=None) -> str:
    prompt = load_prompt("difficulty_judge.txt").format(
        question=question["question"], options=options_block(question["options"]))
    label = str(ask_llm_json(prompt, model=model, temperature=0.0).get("difficulty", "")).lower().strip()
    return label if label in C.DIFFICULTIES else "unknown"


# Wording of each level (FIX-02): hard asks why / compare / trade-off; medium describes a situation.
HARD_WORDING = re.compile(r"\b(why|compare[sd]?|comparison|compared|limitation|trade-?off|advantage|disadvantage|"
                          r"prefer(red)?|better than|worse than|instead of|versus|rather than|weakness)\b", re.I)
SITUATION_WORDING = re.compile(r"(['\"].+['\"])|\b(given|suppose|imagine|a system|an? \w+ (must|needs?|wants?)|"
                               r"in this|for example|if a|if you|you are|a company|a team|a student)\b", re.I)
# A question that opens with a situation: "In a ... task, ...", "When preparing ...", "An email inbox needs ..."
SITUATION_OPENING = re.compile(r"^\s*(in an?|in preparing|when|while|during|after|if|for an?)\b.{10,},|"
                               r"^\s*an? [\w-]+( [\w-]+)? (needs?|must|wants?|has|receives|sees|contains)\b", re.I)


def structure_level(question_text: str) -> str:
    """Deterministic difficulty check from the question's wording (no model).

    hard   = asks why / to compare / about a limitation or trade-off
    medium = describes a concrete situation or example (quoted text, "a system must ...", 2+ sentences)
    easy   = a plain recall question
    It checks the STRUCTURE the level asks for, not how hard the question really is for a student.
    """
    if HARD_WORDING.search(question_text):
        return "hard"
    if (SITUATION_WORDING.search(question_text) or SITUATION_OPENING.search(question_text)
            or len(re.findall(r"[.?!]", question_text)) >= 2):
        return "medium"
    return "easy"


class DifficultyMismatch(ValueError):
    """The question is valid in every other way, but its wording does not fit the requested level."""
    def __init__(self, requested, judged, question=None, checks=None):
        super().__init__(f"difficulty: wording looks {judged}, requested {requested}")
        self.requested, self.judged = requested, judged
        self.question, self.checks = question, checks      # the otherwise-valid question


def validate(raw: dict, chunks, difficulty=None, model=None):
    """Return (MCQ, checks). Raises ValueError with the first failed check."""
    q = check_format(raw, chunks)
    score = grounding_score(q, chunks)
    if score < C.MIN_GROUNDING:
        raise ValueError(f"grounding: only {score:.0%} of the answer's words are in the sources")
    solved = blind_solve(q, chunks, model=model)
    if not solved["answerable"] or solved["answer_index"] != q.correct_index:
        raise ValueError(f"correctness: blind answer {solved['answer_index']} "
                         f"!= key {q.correct_index} (answerable={solved['answerable']})")
    checks = {"grounding": score, "blind_answer_matches": True}
    if difficulty is not None:
        structure = structure_level(q.question)
        checks["structure_level"] = structure
        if structure != difficulty:                     # the gate: deterministic wording check
            raise DifficultyMismatch(difficulty, structure, q, checks)
        # Second opinion from the LLM judge: logged only. On 12 author-labelled questions it
        # called every question "easy" (eval/dev/judge_check.csv), so it does not decide anything.
        checks["judged_difficulty"] = judge_difficulty(q.model_dump(), model=model)
    return q, checks


# ---------------- explanations (FIX-03, FIX-05) ----------------------------------
# The level's format lines (checked case-insensitively, with or without markdown and colon).
LEVEL_LINES = {"easy": ["everyday example"], "medium": ["nlp example"], "hard": ["comparison", "limitation"]}
CITATION = re.compile(r"\[chunks?\s*([\d,\s]+)\]", re.I)
MARKDOWN = re.compile(r"^[#>*\-\s]+|\*\*|__")
OWN_EXAMPLE = ("everyday example",)        # lines that are the model's own example, not lecture facts


def cited_ids(text):
    return {int(n) for group in CITATION.findall(text) for n in re.findall(r"\d+", group)}


def sentences(line):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]


def support(sentence, chunk_text):
    """Share of the sentence's content words (5-letter stems) found in one chunk.

    Word overlap is a simple filter: it catches sentences about things that are not in the
    lecture (for example an invented graph). It does NOT prove that the sentence is true.
    """
    words = content_words(CITATION.sub(" ", sentence))
    if len(words) < 3:
        return 1.0
    stems = {w[:5] for w in content_words(chunk_text)}
    return sum(w[:5] in stems for w in words) / len(words)


def attribute(text, chunks):
    """Attach a citation to every sentence, chosen by the program (not by the model).

    For each sentence, the retrieved chunk with the highest word overlap is cited as [chunk N]
    if the overlap is at least MIN_CITATION_SUPPORT. Sentences that no retrieved chunk supports
    are REMOVED from the text (and counted). Short lines (headings) and the learner's
    "Everyday example" line are kept without a citation.
    Returns (cited_text, report).
    """
    lines_out, cited, unsupported, facts, removed = [], set(), [], 0, []
    for line in CITATION.sub("", text).splitlines():
        line = MARKDOWN.sub("", line).strip()
        if not line:
            continue
        if line.lower().startswith(OWN_EXAMPLE):
            lines_out.append(line)
            continue
        kept = []
        for sent in sentences(line):
            if len(content_words(sent)) < 3:            # heading or very short sentence
                kept.append(sent)
                continue
            facts += 1
            score, best = max(((support(sent, c["text"]), c["chunk_id"]) for c in chunks), default=(0, None))
            if score >= C.MIN_CITATION_SUPPORT:
                end = sent[-1] if sent[-1] in ".!?" else ""
                kept.append(f"{sent[:len(sent) - len(end)]} [chunk {best}]{end}")
                cited.add(best)
            else:
                unsupported.append(sent)
        if kept:
            lines_out.append(" ".join(kept))
    report = {"fact_sentences": facts, "supported_sentences": facts - len(unsupported),
              "unsupported_removed": len(unsupported), "removed_text": [u[:80] for u in unsupported]}
    return "\n\n".join(lines_out), report


def check_explanation(text, chunks, level):
    """Return (problems, report). problems == [] means the explanation is accepted.

    text is the explanation AFTER attribute(): every fact sentence ends with [chunk N].
    """
    by_id = {c["chunk_id"]: c["text"] for c in chunks}
    problems = []
    ids = cited_ids(text)
    invalid = sorted(ids - set(by_id))
    if not ids:
        problems.append("no citation")
    if invalid:
        problems.append(f"cites chunks that were not retrieved: {invalid}")
    unsupported = 0
    fact_sentences = cited_sentences = 0
    for line in text.splitlines():
        if not line.strip() or line.lower().startswith(OWN_EXAMPLE):
            continue
        for sent in sentences(line):
            sent_ids = [i for i in cited_ids(sent) if i in by_id]
            if len(content_words(CITATION.sub(" ", sent))) < 3:
                continue
            fact_sentences += 1
            if sent_ids:
                cited_sentences += 1
                if max(support(sent, by_id[i]) for i in sent_ids) < C.MIN_CITATION_SUPPORT:
                    unsupported += 1
    if fact_sentences and cited_sentences < fact_sentences:
        problems.append(f"{fact_sentences - cited_sentences} sentence(s) without a citation")
    if unsupported:
        problems.append(f"{unsupported} sentence(s) not supported by the chunk they cite")
    plain = MARKDOWN.sub("", text.lower())
    missing = [line for line in LEVEL_LINES[level] if line not in plain]
    if missing:
        problems.append(f"missing format line(s): {missing}")
    words = len(CITATION.sub(" ", text).split())
    if words > C.EXPLANATION_MAX_WORDS[level] * 1.2:          # 20% tolerance
        problems.append(f"too long: {words} words (limit {C.EXPLANATION_MAX_WORDS[level]})")
    report = {"words": words, "cited_chunks": len(ids), "valid_citations": len(ids & set(by_id)),
              "sentence_citation_coverage": round(cited_sentences / max(fact_sentences, 1), 2),
              "unsupported_sentences": unsupported, "format_ok": not missing}
    return problems, report


def grounding_problem(problems):
    """True if a problem is about sources (no/invalid/unsupported citation), not format or length."""
    return any(p.startswith(("no citation", "cites chunks", "too many unsupported")) or "not supported" in p
               or "without a citation" in p for p in problems)


# ---------------- feedback (FIX-04) ------------------------------------------------
PRAISE = re.compile(r"\b(you are|you're|you were|that is|that's|your answer is) (correct|right)\b|\bwell done\b|"
                    r"\bgood job\b|\bgreat job\b|\bgood work\b|\bkeep up\b|\bspot on\b|\bmostly correct\b|"
                    r"\bexcellent\b|\bcorrect!|\bnice work\b|\byou got it\b|\bgreat\b|"
                    r"\b(partially|partly|almost|nearly) (correct|right)\b|\bon the right track\b", re.I)
BLAME = re.compile(r"\bnot quite\b|\bincorrect\b|\bwrong\b|\bnot correct\b|\bmistake\b|\bunfortunately\b", re.I)


def feedback_contradicts(text, correct):
    """True if the feedback says the opposite of the deterministic grade."""
    return bool(BLAME.search(text)) if correct else bool(PRAISE.search(text))
