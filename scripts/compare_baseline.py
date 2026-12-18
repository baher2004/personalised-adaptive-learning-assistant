"""Before / after table: baseline run (eval/baseline_v1, 2026-12-17) vs. the corrected system (eval/).

Both runs used the same inputs: 24 questions (4 topics x 3 levels x 2, seed 42, same chunk rotation),
12 explanations (4 topics x 3 levels), the same simulated learners and the same agent learners.
Every number is read from the saved result files; nothing is typed in by hand.

Run from the project folder:   python scripts/compare_baseline.py   -> eval/before_after.csv and .md
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import bc_config as C

BASE = C.ROOT / "eval" / "baseline_v1"
NOW = C.ROOT / "eval"
LEVELS = C.DIFFICULTIES


def jumps(steps_csv):
    """Within-topic changes of more than one level (easy <-> hard) in the simulated learners."""
    df = pd.read_csv(steps_csv)
    lv = {"easy": 0, "medium": 1, "hard": 2}
    n = 0
    for _, part in df.groupby("learner"):
        s = list(zip(part.topic, part.difficulty))
        n += sum(t1 == t2 and abs(lv[d2] - lv[d1]) > 1 for (t1, d1), (t2, d2) in zip(s, s[1:]))
    return n


def first_answer_hard(steps_csv):
    """Learners whose 2nd question on a topic was already hard after 1 right answer."""
    df = pd.read_csv(steps_csv)
    n = 0
    for _, part in df.groupby(["learner", "topic"]):
        d = list(part.difficulty)
        n += len(d) > 1 and d[0] == "easy" and d[1] == "hard"
    return n


def e2e(path):
    text = Path(path).read_text()
    m = re.search(r"\*\*(\d+) / (\d+) passed\*\*", text)
    return f"{m.group(1)}/{m.group(2)}" if m else "?"


def baseline_numbers():
    s = json.loads((BASE / "partB" / "question_eval_summary.json").read_text())["summary"]
    rows = pd.read_csv(BASE / "partB" / "question_eval_rows.csv")
    rej = {}
    for r in rows.rejected_for:
        for k, v in ast.literal_eval(r).items():
            key = "json" if k.startswith("model did not return") else k
            rej[key] = rej.get(key, 0) + v
    calls = s["model_calls_for_questions"]
    acc = rows[rows.accepted]
    by_level = {lv: f"{int((acc[acc.difficulty == lv].judged_difficulty == lv).sum())}/{int((acc.difficulty == lv).sum())}"
                for lv in LEVELS}
    ex = pd.read_csv(BASE / "partB" / "explanation_eval.csv")
    agent = json.loads((BASE / "agent" / "agent_summary.json").read_text())
    return {
        "Questions accepted": f"{s['accepted']}/{s['questions_requested']} ({s['acceptance_rate']:.0%})",
        "Accepted on the first attempt": f"{round(s['accepted_first_try_rate'] * s['questions_requested'])}/{s['questions_requested']} ({s['accepted_first_try_rate']:.0%})",
        "Model replies: JSON parsed": f"{1 - rej.get('json', 0) / calls:.0%} ({calls - rej.get('json', 0)}/{calls})",
        "Model replies: JSON + schema valid": f"{1 - (rej.get('json', 0) + rej.get('format', 0)) / calls:.0%} ({calls - rej.get('json', 0) - rej.get('format', 0)}/{calls})",
        "Rejections (json / format / grounding / correctness / difficulty)":
            f"{rej.get('json', 0)} / {rej.get('format', 0)} / {rej.get('grounding', 0)} / {rej.get('correctness', 0)} / not checked",
        "Accepted questions whose wording matches the level": "not checked",
        "Mean grounding of accepted questions": f"{s['mean_grounding_accepted']:.2f}",
        "Difficulty agreement (judge vs requested)": f"{s['difficulty_agreement']:.0%} of accepted (no gate)",
        "Difficulty agreement by level (easy / medium / hard)": " / ".join(by_level[lv] for lv in LEVELS),
        "Explanations with at least one citation": f"{int((ex.cited_chunks > 0).sum())}/{len(ex)}",
        "Citation validity (cited ids that were retrieved)": f"{ex.citation_validity.dropna().mean():.0%}",
        "Sentences supported by the chunk they cite": "not measured",
        "Explanation words easy / medium / hard": " / ".join(f"{ex[ex.level == lv].words.mean():.0f}" for lv in LEVELS),
        "Explanations following the level format": "not checked",
        "Feedback contradicting the grade": "not measured (1 seen in the app walkthrough)",
        "Within-topic jumps over one level (simulated learners)": str(jumps(BASE / "partB" / "simulated_learners_steps.csv")),
        "Easy -> hard after one right answer (simulated learners)": str(first_answer_hard(BASE / "partB" / "simulated_learners_steps.csv")),
        "Agent: valid LLM choices": f"{agent['llm_valid_choices']}/{agent['steps_with_a_real_choice']}",
        "Agent: actions used with the real model": f"{len(agent['action_counts'])} of 8",
        "Agent: reasons contradicting the state": "not checked (1 seen in the walkthrough)",
        "End-to-end scenarios": e2e(BASE / "partC" / "e2e_tests.md"),
        "Seconds per question": f"{s['mean_seconds_per_question']}",
    }


def current_numbers():
    s = json.loads((NOW / "partB" / "question_eval_summary.json").read_text())
    q, x, fb = s["questions"], s["explanations"], s["feedback"]
    n = q["questions_requested"]
    calls = q["model_calls_for_questions"]
    ex = pd.read_csv(NOW / "partB" / "explanation_eval.csv")
    agent = json.loads((NOW / "agent" / "agent_summary.json").read_text())
    first = round(q["accepted_first_try_rate"] * n)
    return {
        "Questions accepted": f"{q['accepted']}/{n} ({q['acceptance_rate']:.0%})",
        "Accepted on the first attempt": f"{first}/{n} ({q['accepted_first_try_rate']:.0%})",
        "Model replies: JSON parsed": f"{q['json_parse_valid_rate']:.0%} ({calls - q['rejected_json']}/{calls})",
        "Model replies: JSON + schema valid": f"{q['json_and_format_valid_rate']:.0%} ({calls - q['rejected_json'] - q['rejected_format']}/{calls})",
        "Rejections (json / format / grounding / correctness / difficulty)":
            f"{q['rejected_json']} / {q['rejected_format']} / {q['rejected_grounding']} / {q['rejected_correctness']} / {q['rejected_difficulty']}",
        "Accepted questions whose wording matches the level":
            q["accepted_with_difficulty_confirmed"] + " (easy / medium / hard: "
            + " / ".join(q["accepted_with_difficulty_confirmed_by_level"][lv] for lv in LEVELS) + ")",
        "Mean grounding of accepted questions": f"{q['mean_grounding_accepted']:.2f}" if q["mean_grounding_accepted"] is not None else "-",
        "Difficulty agreement (judge vs requested)":
            (f"LLM judge: {q['llm_judge_agreement_accepted']:.0%} of accepted (judge scored {s['difficulty_judge_check']['judge_accuracy']:.0%} on labelled questions); "
             f"wording check: {q['candidate_difficulty_agreement']:.0%} of candidates before the gate")
            if q["llm_judge_agreement_accepted"] is not None else "-",
        "Difficulty agreement by level (easy / medium / hard)":
            "LLM judge " + " / ".join(q["llm_judge_agreement_accepted_by_level"][lv] for lv in LEVELS)
            + "; wording " + " / ".join(q["candidate_difficulty_agreement_by_level"][lv] for lv in LEVELS),
        "Explanations with at least one citation": x["with_at_least_one_citation"],
        "Citation validity (cited ids that were retrieved)": f"{x['citation_validity_mean']:.0%}",
        "Sentences supported by the chunk they cite": f"{x['unsupported_sentences_total']} unsupported shown; "
            f"{x['generated_sentences_removed_as_unsupported']} generated sentences removed; "
            f"{x['mean_sentence_citation_coverage']:.0%} of shown sentences cited",
        "Explanation words easy / medium / hard": " / ".join(f"{ex[ex.level == lv].words.mean():.0f}" for lv in LEVELS),
        "Explanations following the level format": x["format_ok"] + f" (status: {x['status']})",
        "Feedback contradicting the grade":
            f"{fb['final_feedback_contradicting_grade']}/{fb['feedback_messages']} shown; LLM text replaced {fb['llm_text_replaced_by_template']} times",
        "Within-topic jumps over one level (simulated learners)": str(jumps(NOW / "partB" / "simulated_learners_steps.csv")),
        "Easy -> hard after one right answer (simulated learners)": str(first_answer_hard(NOW / "partB" / "simulated_learners_steps.csv")),
        "Agent: valid LLM choices": f"{agent['llm_valid_choices']}/{agent['steps_with_a_real_choice']}",
        "Agent: actions used with the real model": f"{len(agent['actions_used_with_real_model'])} of 8",
        "Agent: reasons contradicting the state": f"{agent['llm_reasons_replaced_for_contradicting_state']} detected and replaced",
        "End-to-end scenarios": e2e(NOW / "partC" / "e2e_tests.md"),
        "Seconds per question": f"{q['mean_seconds_per_question']}",
    }


if __name__ == "__main__":
    before, after = baseline_numbers(), current_numbers()
    table = pd.DataFrame({"metric": list(before), "before (baseline_v1)": list(before.values()),
                          "after (corrected)": [after.get(k, "-") for k in before]})
    table.to_csv(NOW / "before_after.csv", index=False)
    md = ["| Metric | Before | After |", "|---|---|---|"] + [
        f"| {r.metric} | {r._2} | {r._3} |" for r in table.itertuples()]
    (NOW / "before_after.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
