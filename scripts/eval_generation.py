"""Part B evaluation on the REAL lectures with the REAL LLM (Qwen2.5-Instruct on a Colab GPU).

Same inputs as the baseline run (eval/baseline_v1), so before/after is a fair comparison:
1. Questions: 4 topics x 3 difficulties x 2 = 24 questions (same topics, same chunk rotation, seed 42).
   - JSON validity, format validity, retries, reasons for rejection
   - grounding score, blind-solve agreement, difficulty judge
   - difficulty agreement of ALL candidates that passed the other checks (measured before the
     difficulty gate, so it is not 100% by construction)
2. Explanations: 4 topics x 3 levels, with the checked explain_validated()
   - status (accepted / grounded_only / fallback), citation coverage and validity, support, format, length
3. Feedback: every accepted question is answered once right and once wrong
   - how often the LLM's feedback contradicted the grade and was replaced by the template
4. Difficulty judge check on 12 author-labelled questions (eval/dev/judge_calibration.csv).
5. Generator comparison: main model vs a second open model on 5 question prompts.
6. Writes a new rubric sheet for the 2 human raters (eval/human/rubric_sheet.csv) if there is none.

Development mode (python scripts/eval_generation.py --dev) uses OTHER lecture chunks
(it skips the chunks the evaluation uses) and writes to eval/dev/, so prompts are not tuned
on the evaluation set.

Run from the project folder:   python scripts/eval_generation.py
"""
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import bc_config as C
from generation import generator
from generation.context import context_for_question, topic_pool
from generation.generator import QuestionGenerationError, explain_validated, generate_question, grade_answer
from generation.validation import feedback_contradicts, judge_difficulty

DEV = "--dev" in sys.argv
OUT = C.ROOT / "eval" / "dev" if DEV else C.EVAL_B_DIR
OUT.mkdir(parents=True, exist_ok=True)


def reset_stats():
    from generation.llm import JSON_REPAIRS
    for key in JSON_REPAIRS:
        JSON_REPAIRS[key] = 0
    for key in generator.STATS:
        generator.STATS[key] = {} if key == "rejections" else [] if isinstance(generator.STATS[key], list) else 0


def start_rotation():
    """Evaluation: start at the first chunks (like the baseline). Dev: skip the first 10 chunks."""
    return {t: [c["chunk_id"] for c in topic_pool(t)[:10]] for t in C.LEARNING_TOPICS} if DEV else {}


def question_eval(model, plan, used):
    """Generate one question per (topic, difficulty) in plan. Returns rows."""
    rows = []
    for topic, difficulty in plan:
        focus_id, chunks = context_for_question(topic, used.setdefault(topic, []))
        used[topic].append(focus_id)
        before = dict(generator.STATS["rejections"])
        start = time.time()
        try:
            q = generate_question(chunks, difficulty, model=model)
            rows.append({"model": model, "topic": topic, "difficulty": difficulty, "accepted": True,
                         "attempts": q["attempts"], "grounding": q["checks"]["grounding"],
                         "blind_answer_matches": True, "judged_difficulty": q["checks"]["judged_difficulty"],
                         "structure_level": q["checks"]["structure_level"],
                         "difficulty_confirmed": q["checks"]["difficulty_confirmed"],
                         "seconds": round(time.time() - start, 1), "question": q, "chunks": chunks})
        except QuestionGenerationError as error:
            rows.append({"model": model, "topic": topic, "difficulty": difficulty, "accepted": False,
                         "attempts": C.MAX_RETRIES + 1, "seconds": round(time.time() - start, 1),
                         "messages": str(error)[:400]})
        after = generator.STATS["rejections"]
        rows[-1]["rejected_for"] = {k: after.get(k, 0) - before.get(k, 0) for k in after if after.get(k, 0) - before.get(k, 0)}
        print(model, topic, difficulty, rows[-1]["accepted"], rows[-1]["seconds"], rows[-1]["rejected_for"], flush=True)
    return rows


def agreement_by_level(pairs):
    out = {}
    for level in C.DIFFICULTIES:
        p = [j for r, j in pairs if r == level]
        out[level] = f"{sum(j == level for j in p)}/{len(p)}"
    return out


def summarise_questions(rows, stats):
    df = pd.DataFrame(rows)
    acc = df[df.accepted]
    calls = max(stats["attempts"], 1)
    rej = stats["rejections"]
    pairs = stats["difficulty_candidates"]           # (requested, wording level) of every otherwise-valid candidate
    judge = stats["judge_labels"]                    # (requested, LLM judge label) of accepted questions
    return {
        "questions_requested": len(df),
        "accepted": int(df.accepted.sum()),
        "acceptance_rate": round(df.accepted.mean(), 3),
        "accepted_first_try_rate": round((acc.attempts == 1).sum() / len(df), 3),
        "model_calls_for_questions": stats["attempts"],
        "json_parse_valid_rate": round(1 - rej.get("json", 0) / calls, 3),
        "json_and_format_valid_rate": round(1 - (rej.get("json", 0) + rej.get("format", 0)) / calls, 3),
        "rejected_json": rej.get("json", 0),
        "json_replies_plain_repaired_failed": dict(__import__("generation.llm", fromlist=["x"]).JSON_REPAIRS),
        "rejected_format": rej.get("format", 0),
        "rejected_grounding": rej.get("grounding", 0),
        "rejected_correctness": rej.get("correctness", 0),
        "rejected_difficulty": rej.get("difficulty", 0),
        "mean_grounding_accepted": round(acc.grounding.mean(), 3) if len(acc) else None,
        "candidate_difficulty_agreement": round(sum(r == j for r, j in pairs) / len(pairs), 3) if pairs else None,
        "candidate_difficulty_agreement_by_level": agreement_by_level(pairs),
        "wording_levels_of_candidates": dict(Counter(j for _, j in pairs)),
        "llm_judge_agreement_accepted": round(sum(r == j for r, j in judge) / len(judge), 3) if judge else None,
        "llm_judge_agreement_accepted_by_level": agreement_by_level(judge),
        "accepted_with_difficulty_confirmed": f"{int(acc.difficulty_confirmed.sum()) if len(acc) else 0}/{len(acc)}",
        "accepted_with_difficulty_confirmed_by_level": {
            lv: f"{int(acc[acc.difficulty == lv].difficulty_confirmed.sum()) if len(acc) else 0}/{int((acc.difficulty == lv).sum()) if len(acc) else 0}"
            for lv in C.DIFFICULTIES},
        "accepted_by_level": {lv: f"{int(acc[acc.difficulty == lv].shape[0])}/{int(df[df.difficulty == lv].shape[0])}"
                              for lv in C.DIFFICULTIES},
        "mean_seconds_per_question": round(df.seconds.mean(), 1),
    }


def explanation_eval():
    rows, examples = [], {}
    for topic in C.LEARNING_TOPICS:
        for level in C.DIFFICULTIES:
            start = time.time()
            e = explain_validated(topic, level, focus=f"key ideas and examples of {topic}" if DEV else None)
            r = e["report"]
            rows.append({"topic": topic, "level": level, "status": e["status"], "attempts": e["attempts"],
                         "retrieved_more": e["retrieved_more"], "words": r["words"],
                         "cited_chunks": r["cited_chunks"], "valid_citations": r["valid_citations"],
                         "has_citation": r["cited_chunks"] > 0,
                         "citation_validity": round(r["valid_citations"] / r["cited_chunks"], 2) if r["cited_chunks"] else None,
                         "sentence_citation_coverage": r["sentence_citation_coverage"],
                         "unsupported_sentences": r["unsupported_sentences"], "format_ok": r["format_ok"],
                         "fact_sentences": r["fact_sentences"], "unsupported_removed": r["unsupported_removed"],
                         "removed_text": " | ".join(r["removed_text"]),
                         "problems": "; ".join(e["problems"]), "seconds": round(time.time() - start, 1)})
            examples[f"{topic} | {level}"] = {"status": e["status"], "text": e["text"]}
            print(topic, level, {k: rows[-1][k] for k in ("status", "attempts", "words", "problems")}, flush=True)
    return pd.DataFrame(rows), examples


def feedback_eval(question_rows):
    rows = []
    for r in question_rows:
        if not r["accepted"]:
            continue
        q = r["question"]
        for kind, choice in (("right", q["correct_index"]), ("wrong", (q["correct_index"] + 1) % 4)):
            g = grade_answer(q, choice, chunks=r["chunks"])
            rows.append({"topic": q["topic"], "difficulty": q["difficulty"], "answer": kind,
                         "graded_correct": g["correct"], "feedback_source": g["feedback_source"],
                         "final_text_contradicts": feedback_contradicts(g["feedback_body"], g["correct"]),
                         "feedback": g["feedback"]})
    return pd.DataFrame(rows)


def judge_check():
    cal = pd.read_csv(C.ROOT / "eval" / "dev" / "judge_calibration.csv")
    cal["judged"] = [judge_difficulty({"question": r.question, "options": r.options.split(" | ")})
                     for r in cal.itertuples()]
    cal["match"] = cal.judged == cal.level
    from generation.validation import structure_level
    cal["wording_level"] = cal.question.map(structure_level)        # author wrote both: weak evidence
    return cal


def rubric_sheet(questions, n=20, seed=C.SEED):
    random.Random(seed).shuffle(questions)
    picked = []
    for topic in C.LEARNING_TOPICS:                       # 5 per topic, mixed difficulty
        picked += [q for q in questions if q["topic"] == topic][:5]
    rows = []
    for i, q in enumerate(picked[:n], 1):
        rows.append({"id": i, "topic": q["topic"], "requested_difficulty": q["difficulty"],
                     "question": q["question"],
                     "options": " | ".join(f"{j}) {o}" for j, o in enumerate(q["options"])),
                     "key": q["correct_index"], "source": f"{q['source']} p.{q['page']}",
                     **{f"{r}_{c}": "" for r in ("rater1", "rater2")
                        for c in ("grounded", "correct", "clear", "difficulty_ok")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if DEV:
        plan = [(t, d) for t in C.LEARNING_TOPICS for d in C.DIFFICULTIES]           # 12, other chunks
    else:
        plan = [(t, d) for t in C.LEARNING_TOPICS for d in C.DIFFICULTIES for _ in range(2)]   # 24, as baseline

    reset_stats()
    rows = question_eval(C.GEN_MODEL, plan, used=start_rotation())
    main_summary = summarise_questions(rows, generator.STATS)
    accepted = [r["question"] for r in rows if r["accepted"]]
    with open(OUT / "generated_questions.jsonl", "w", encoding="utf-8") as f:
        for q in accepted:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("question", "chunks")} for r in rows]).to_csv(
        OUT / "question_eval_rows.csv", index=False)

    fb = feedback_eval(rows)
    fb.to_csv(OUT / "feedback_eval.csv", index=False)
    feedback_summary = {
        "feedback_messages": len(fb),
        "llm_text_used": int((fb.feedback_source == "llm").sum()),
        "llm_text_replaced_by_template": int(fb.feedback_source.str.startswith("template").sum()),
        "final_feedback_contradicting_grade": int(fb.final_text_contradicts.sum()),
    }

    expl, examples = explanation_eval()
    expl.to_csv(OUT / "explanation_eval.csv", index=False)
    (OUT / "explanation_examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))

    cal = judge_check()
    cal.to_csv(OUT / "judge_check.csv", index=False)
    judge_summary = {"author_labelled_questions": len(cal), "judge_accuracy": round(cal.match.mean(), 3),
                     "wording_check_accuracy": round((cal.wording_level == cal.level).mean(), 3),
                     "by_level": {lv: f"{int(cal[cal.level == lv].match.sum())}/{int((cal.level == lv).sum())}"
                                  for lv in C.DIFFICULTIES}}

    comparison = []
    if not DEV:
        comparison_plan = [(C.LEARNING_TOPICS[i % 4], d) for i, d in enumerate(["easy", "medium", "hard", "medium", "easy"])]
        for model in (C.GEN_MODEL, C.COMPARE_MODEL):
            reset_stats()
            cmp_rows = question_eval(model, comparison_plan, used={})
            comparison.append({"model": model, **summarise_questions(cmp_rows, generator.STATS)})
        pd.DataFrame(comparison).to_csv(OUT / "generator_comparison.csv", index=False)

        C.HUMAN_EVAL_DIR.mkdir(parents=True, exist_ok=True)
        sheet = C.HUMAN_EVAL_DIR / "rubric_sheet.csv"
        if not sheet.exists():                                # never overwrite the raters' scores
            rubric_sheet(accepted).to_csv(sheet, index=False)

    expl_summary = {
        "explanations": len(expl),
        "status": dict(Counter(expl.status)),
        "with_at_least_one_citation": f"{int(expl.has_citation.sum())}/{len(expl)}",
        "citation_validity_mean": round(expl.citation_validity.dropna().mean(), 3),
        "mean_sentence_citation_coverage": round(expl.sentence_citation_coverage.mean(), 3),
        "unsupported_sentences_total": int(expl.unsupported_sentences.sum()),
        "generated_sentences_removed_as_unsupported": f"{int(expl.unsupported_removed.sum())} of {int(expl.fact_sentences.sum())}",
        "format_ok": f"{int(expl.format_ok.sum())}/{len(expl)}",
        "mean_words_by_level": {lv: round(expl[expl.level == lv].words.mean(), 1) for lv in C.DIFFICULTIES},
        "mean_seconds": round(expl.seconds.mean(), 1),
    }
    config = {k: getattr(C, k) for k in ("GEN_MODEL", "COMPARE_MODEL", "TEMPERATURE", "SEED", "CONTEXT_K",
                                         "MIN_CHUNK_WORDS", "MAX_RETRIES", "MIN_GROUNDING", "EXPLANATION_MAX_WORDS",
                                         "EXPLANATION_RETRIES", "MIN_CITATION_SUPPORT")}
    summary = {"mode": "development (other chunks)" if DEV else "evaluation (same inputs as baseline)",
               "questions": main_summary, "explanations": expl_summary, "feedback": feedback_summary,
               "difficulty_judge_check": judge_summary, "config": config}
    (OUT / "question_eval_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if comparison:
        print(pd.DataFrame(comparison).to_string(index=False))
