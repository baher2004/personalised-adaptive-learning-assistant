"""Part B public functions (the shared contract from Team Work Plan v2).

generate_explanation(chunks, level) -> str
generate_question(chunks, difficulty) -> dict
grade_answer(question, learner_choice) -> {"correct": bool, "feedback": str}

Optional keyword arguments (focus, avoid, model) only add behaviour; calls written for the
contract still work unchanged.

explain_validated(topic, level) is the checked version used by the app: it retrieves, writes,
checks the citations and the level format, retries (the last try retrieves more chunks), and
never shows unsupported text - if nothing passes, it shows the lecture text itself.
"""
import re

import bc_config as C
from generation.context import context_for_explanation, format_context
from generation.llm import ask_llm, ask_llm_json, load_prompt
from generation.validation import (DifficultyMismatch, attribute, judge_difficulty, check_explanation, feedback_contradicts,
                                   grounding_problem, validate)

# Counters used by the evaluation tables (JSON validity, retries, reasons for rejection).
STATS = {"questions_requested": 0, "attempts": 0, "accepted_first_try": 0,
         "accepted_after_retry": 0, "failed": 0, "rejections": {}, "difficulty_candidates": [],
         "judge_labels": [], "accepted_difficulty_unconfirmed": 0}


class QuestionGenerationError(RuntimeError):
    pass


# ---------------- explanations ----------------------------------------------------
def trim_to_sentence(text):
    """If the length budget cut the text mid-sentence, drop the unfinished last sentence."""
    text = text.strip()
    if re.search(r"[.!?)\]]$", text):
        return text
    cut = max(text.rfind(". "), text.rfind(".\n"), text.rfind("]."))
    return text[:cut + 2].strip() if cut > 0 else text


def generate_explanation(chunks, level, focus=None, topic=None, model=None, seed=None):
    """One model call: explain the topic from the chunks in the format of the learner's level.

    focus: optional text of a question the learner got wrong; the explanation then
    concentrates on that gap (adaptation to performance).
    """
    if level not in C.DIFFICULTIES:
        raise ValueError(f"level must be one of {C.DIFFICULTIES}")
    topic = topic or (chunks[0]["topic"] if chunks else "this topic")
    focus_text = ""
    if focus:
        focus_text = (f"\nThe student just answered this question wrongly: \"{focus}\".\n"
                      "Focus your explanation on the idea needed to answer it (do not just give the answer).\n")
    prompt = load_prompt("explanation.txt").format(
        topic=topic, level=level, level_guide=load_prompt(f"explanation_{level}.txt"),
        focus=focus_text, context=format_context(chunks), max_words=C.EXPLANATION_MAX_WORDS[level])
    text = ask_llm(prompt, model=model, seed=seed, max_new_tokens=C.EXPLANATION_TOKENS[level])
    return trim_to_sentence(text)


def lecture_fallback(chunks):
    """Shown when no generated explanation passes the source checks: the lecture text itself."""
    quotes = "\n".join(f"- {c['text']} [chunk {c['chunk_id']}]" for c in chunks[:2])
    return ("I could not write an explanation that is clearly supported by the course material, "
            "so here is what the lecture itself says:\n" + quotes)


def explain_validated(topic, level, focus=None, model=None, k=None):
    """Retrieve -> explain -> check; retry; the last try retrieves twice as many chunks.

    Returns {"text", "chunks", "cited", "status", "attempts", "problems", "report"}.
    status: "accepted"      all checks passed
            "grounded_only" sources are fine but the level format/length was not followed
            "fallback"      no attempt had valid, supported citations -> lecture text is shown
    """
    k = k or C.CONTEXT_K
    tries = [k] * C.EXPLANATION_RETRIES + [k * 2]          # e.g. 5, 5, 10 chunks
    best, chunks = None, []
    for attempt, size in enumerate(tries, 1):
        chunks = context_for_explanation(topic, query=focus, k=size)
        raw = generate_explanation(chunks, level, focus=focus, topic=topic, model=model,
                                   seed=C.SEED + attempt)
        text, attribution = attribute(raw, chunks)              # the program cites each sentence
        problems, report = check_explanation(text, chunks, level)
        if attribution["unsupported_removed"] * 3 > attribution["fact_sentences"] \
                or attribution["supported_sentences"] < 2:
            problems.insert(0, f"too many unsupported sentences: {attribution['unsupported_removed']} "
                               f"of {attribution['fact_sentences']}")
        report.update(attribution)
        result = {"text": text, "chunks": chunks, "attempts": attempt, "problems": problems,
                  "report": report, "retrieved_more": size > k, "raw": raw}
        if not problems:
            return {**result, "status": "accepted", "cited": cited_chunks(text, chunks)}
        if not grounding_problem(problems) and (best is None or len(problems) < len(best["problems"])):
            best = result
    if best is not None:
        return {**best, "attempts": len(tries), "status": "grounded_only",
                "cited": cited_chunks(best["text"], best["chunks"])}
    text = lecture_fallback(chunks)
    report = {**check_explanation(text, chunks, level)[1], "fact_sentences": 0, "supported_sentences": 0,
              "unsupported_removed": 0, "removed_text": []}
    return {"text": text, "chunks": chunks, "attempts": len(tries), "status": "fallback",
            "problems": problems, "report": report, "retrieved_more": True, "cited": chunks[:2]}


def cited_chunks(text, chunks):
    from generation.validation import cited_ids
    ids = cited_ids(text)
    return [c for c in chunks if c["chunk_id"] in ids]


# ---------------- questions ------------------------------------------------------
def question_prompt(chunks, difficulty, avoid=()):
    avoid_text = ""
    if avoid:
        avoid_text = "- Do NOT repeat these earlier questions:\n" + "\n".join(f"  * {a}" for a in avoid[-5:]) + "\n"
    ids = [c["chunk_id"] for c in chunks]
    return load_prompt("question.txt").format(
        difficulty=difficulty, level_guide=load_prompt(f"question_{difficulty}.txt"), avoid=avoid_text,
        chunk_ids=", ".join(map(str, ids)), first_id=ids[0] if ids else 0, context=format_context(chunks))


def reason_of(error):
    """Short name of why a candidate question was rejected (for the evaluation tables)."""
    text = str(error)
    if text.startswith("model did not return") or text.startswith("model JSON"):
        return "json"
    return text.split(":")[0] if isinstance(error, ValueError) else "llm_error"


def generate_question(chunks, difficulty, avoid=(), model=None):
    """Generate one validated MCQ. Tries 1 + MAX_RETRIES times, then raises.

    Hard checks (never relaxed): JSON + format, grounding, blind solve (answer key).
    Difficulty (wording check): a mismatch triggers a retry. If EVERY attempt failed and at least
    one of them failed ONLY on difficulty, that otherwise-valid question is returned with
    checks["difficulty_confirmed"] = False, so the learner still gets a correct question.
    avoid: questions already asked, so the model does not repeat them.
    """
    if difficulty not in C.DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {C.DIFFICULTIES}")
    prompt = question_prompt(chunks, difficulty, avoid)

    STATS["questions_requested"] += 1
    reasons, unconfirmed = [], None
    for attempt in range(C.MAX_RETRIES + 1):
        STATS["attempts"] += 1
        try:
            raw = ask_llm_json(prompt, model=model, prefill='{"question": "',
                               seed=C.SEED + attempt + STATS["attempts"])
            q, checks = validate(raw, chunks, difficulty=difficulty, model=model)
            STATS["difficulty_candidates"].append((difficulty, checks["structure_level"]))
            STATS["judge_labels"].append((difficulty, checks["judged_difficulty"]))
        except Exception as error:           # invalid question, or the model call failed
            if isinstance(error, DifficultyMismatch):
                STATS["difficulty_candidates"].append((error.requested, error.judged))
                if unconfirmed is None:
                    unconfirmed = (error.question, error.checks, attempt)
            reason = reason_of(error)
            STATS["rejections"][reason] = STATS["rejections"].get(reason, 0) + 1
            reasons.append(str(error)[:120])
            continue
        STATS["accepted_first_try" if attempt == 0 else "accepted_after_retry"] += 1
        checks["difficulty_confirmed"] = True
        return finish_question(q, checks, chunks, difficulty, attempt + 1)
    if unconfirmed is not None:                    # valid, but the wording did not fit the level
        q, checks, _ = unconfirmed
        checks.update({"difficulty_confirmed": False,
                       "judged_difficulty": judge_difficulty(q.model_dump(), model=model)})
        STATS["accepted_difficulty_unconfirmed"] += 1
        STATS["judge_labels"].append((difficulty, checks["judged_difficulty"]))
        return finish_question(q, checks, chunks, difficulty, C.MAX_RETRIES + 1)
    STATS["failed"] += 1
    raise QuestionGenerationError("no valid question: " + " | ".join(reasons))


def finish_question(q, checks, chunks, difficulty, attempts):
    question = q.model_dump()
    source = next(c for c in chunks if c["chunk_id"] == q.source_chunk_id)
    question.update({"difficulty": difficulty, "topic": source["topic"],
                     "source": source["source"], "page": source["page"],
                     "attempts": attempts, "checks": checks})
    return question


# ---------------- grading and feedback ---------------------------------------------
def grade_answer(question, learner_choice, chunks=None, model=None):
    """Deterministic grading (choice == correct_index) + feedback adapted to the learner.

    The LLM writes the feedback text only; it never decides correctness. If its text
    contradicts the grade (e.g. praise after a wrong answer) or the LLM fails, a fixed
    template is used instead (FIX-04).
    """
    correct = int(learner_choice) == int(question["correct_index"])
    options = question["options"]
    right = options[question["correct_index"]]
    chosen = options[int(learner_choice)] if 0 <= int(learner_choice) < 4 else "(no answer)"
    level = question.get("difficulty", "medium")
    prefix = "✅ Correct! " if correct else f"❌ Not quite — the right answer is: {right}. "
    if correct:
        template = f"Your answer \"{right}\" is right. {question['explanation']}"
    else:
        template = f"You chose \"{chosen}\", which is not the right answer. {question['explanation']}"
    text, source_of_text = template, "template"
    try:
        prompt = load_prompt("feedback_correct.txt" if correct else "feedback_wrong.txt").format(
            max_words=C.FEEDBACK_MAX_WORDS.get(level, 60), question=question["question"],
            chosen=chosen, correct=right, level=level,
            context=format_context(chunks) if chunks else question["explanation"])
        generated = ask_llm(prompt, model=model, max_new_tokens=160)
        if generated.strip() and not feedback_contradicts(generated, correct):
            text, source_of_text = trim_to_sentence(generated), "llm"
        else:
            source_of_text = "template (LLM text contradicted the grade)"
    except Exception:
        source_of_text = "template (LLM unavailable)"
    source = f" (Source: {question.get('source', '?')}, page {question.get('page', '?')})"
    return {"correct": correct, "feedback": prefix + text + source, "feedback_body": text,
            "feedback_source": source_of_text}
