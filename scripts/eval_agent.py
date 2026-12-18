"""Evaluate the tutor agent (bonus) with REAL retrieval, REAL generation and REAL LLM decisions.

Two SIMULATED learners (not real people) answer the agent's real questions:
  struggling: right 30% of the time      strong: right 90% of the time
The right/wrong sequence is fixed by a seed, so the baseline sees exactly the same answers.

Baseline = the mandatory core loop without the agent: every turn it asks a question at the
profile's level, re-explains only when the rule says so, and follows next_step() for topics.
Its actions do not depend on the generated text, so it is replayed on the same answers
without generating content (labelled as such in the results).

Run from the project folder:   python scripts/eval_agent.py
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
from agent.tutor_agent import ACTIONS, TutorAgent
from generation.generator import QuestionGenerationError
from app.tutor import TutorSession
from learner.profile import LearnerProfile

LEARNERS = {"struggling": 0.3, "strong": 0.9}
TURNS = 6
OUT = C.EVAL_AGENT_DIR
OUT.mkdir(parents=True, exist_ok=True)


def answer_sequence(p, seed):
    rng = random.Random(seed)
    return [rng.random() < p for _ in range(TURNS)]


def run_agent(name, answers):
    agent = TutorAgent(TutorSession())
    turns = []
    for turn, correct in enumerate(answers, 1):
        start = time.time()
        try:
            events = agent.run_until_question()
        except QuestionGenerationError as error:          # recorded, not hidden
            turns.append({"learner": name, "turn": turn, "actions": ["NO_VALID_QUESTION"], "chosen_by": [],
                          "topic": agent.s.profile.current_topic, "difficulty": None, "correct": None,
                          "mastery_after": None, "seconds": round(time.time() - start, 1),
                          "error": str(error)[:300]})
            print(turns[-1], flush=True)
            break
        q = agent.s.question
        if q is None:                                          # FINISH
            break
        choice = q["correct_index"] if correct else (q["correct_index"] + 1) % 4
        result = agent.receive_answer(choice)
        turns.append({"learner": name, "turn": turn, "actions": [e["action"] for e in events],
                      "chosen_by": [e["chosen_by"] for e in events],
                      "topic": q["topic"], "difficulty": q["difficulty"], "correct": result["correct"],
                      "mastery_after": round(agent.s.profile.mastery(q["topic"]), 2),
                      "seconds": round(time.time() - start, 1)})
        print(turns[-1], flush=True)
    for step in agent.trace:
        step["learner"] = name
    return turns, agent.trace, agent.reasons_replaced


def run_baseline(name, answers):
    """Core loop policy replayed on the same answers (no content generation needed)."""
    profile = LearnerProfile(C.LEARNING_TOPICS)
    turns, reexplain_next = [], False
    for turn, correct in enumerate(answers, 1):
        topic = profile.current_topic
        actions = (["REEXPLAIN_FOCUSED"] if reexplain_next else []) + ["ASK_QUESTION"]
        difficulty = profile.difficulty(topic)
        profile.update(topic, correct)
        step = profile.next_step()
        profile.current_topic = step["topic"]
        reexplain_next = step["reexplain"]
        turns.append({"learner": name, "turn": turn, "actions": actions, "topic": topic,
                      "difficulty": difficulty, "correct": correct})
    return turns


def summarise(turns, policy):
    rows = []
    for name in LEARNERS:
        everything = [x for x in turns if x["learner"] == name]
        t = [x for x in everything if x.get("correct") is not None]          # turns with an answered question
        acts = Counter(a for x in t for a in x["actions"])
        rows.append({"policy": policy, "learner": name, "turns": len(t),
                     "turns_without_a_valid_question": len(everything) - len(t),
                     "accuracy": round(sum(x["correct"] for x in t) / max(len(t), 1), 2),
                     "teaching_actions": acts["EXPLAIN"] + acts["REEXPLAIN_FOCUSED"] + acts["RETRIEVE_MORE_AND_EXPLAIN"] + acts["NEXT_TOPIC"],
                     "focused_reexplain": acts["REEXPLAIN_FOCUSED"],
                     "retrieve_more": acts["RETRIEVE_MORE_AND_EXPLAIN"],
                     "easier_questions": acts["ASK_EASIER"], "harder_questions": acts["ASK_HARDER"],
                     "topic_switches": acts["NEXT_TOPIC"] if policy == "agent" else
                     sum(1 for a, b in zip(t, t[1:]) if a["topic"] != b["topic"]),
                     "topics_reached": len({x["topic"] for x in t}),
                     "difficulties": " ".join(x["difficulty"][0].upper() for x in t)})
    return rows


if __name__ == "__main__":
    agent_turns, traces, replaced = [], [], 0
    sequences = {name: answer_sequence(p, C.SEED + i) for i, (name, p) in enumerate(LEARNERS.items())}
    for name, answers in sequences.items():
        turns, trace, n = run_agent(name, answers)
        agent_turns += turns
        traces += trace
        replaced += n
    base_turns = [row for name, answers in sequences.items() for row in run_baseline(name, answers)]

    decisions = [s for s in traces if len(s["allowed"]) > 1]
    llm_valid = sum(1 for s in decisions if s["chosen_by"] == "llm")
    decision_summary = {
        "agent_steps": len(traces),
        "steps_with_a_real_choice": len(decisions),
        "llm_valid_choices": llm_valid,
        "llm_valid_choice_rate": round(llm_valid / max(len(decisions), 1), 3),
        "rule_fallbacks": sum(1 for s in decisions if s["chosen_by"] == "fallback"),
        "action_counts": dict(Counter(s["action"] for s in traces)),
        "actions_used_with_real_model": sorted({s["action"] for s in traces}),
        "actions_tested_only_by_unit_tests": sorted(set(ACTIONS) - {s["action"] for s in traces}),
        "llm_reasons_replaced_for_contradicting_state": replaced,
        "question_level_jumps_easy_to_hard": sum(1 for name in LEARNERS for a, b in zip(
            [t["difficulty"] for t in agent_turns if t["learner"] == name],
            [t["difficulty"] for t in agent_turns if t["learner"] == name][1:]) if a == "easy" and b == "hard"),
        "mean_seconds_per_turn": round(sum(t["seconds"] for t in agent_turns) / max(len(agent_turns), 1), 1),
        "answer_sequences": {k: ["R" if c else "W" for c in v] for k, v in sequences.items()},
    }
    pd.DataFrame(summarise(agent_turns, "agent") + summarise(base_turns, "core loop (baseline)")).to_csv(
        OUT / "agent_vs_baseline.csv", index=False)
    pd.DataFrame(agent_turns).to_csv(OUT / "agent_turns.csv", index=False)
    with open(OUT / "decision_traces.jsonl", "w", encoding="utf-8") as f:
        for s in traces:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (OUT / "agent_summary.json").write_text(json.dumps(decision_summary, indent=1))
    print(json.dumps(decision_summary, indent=1))
    print(pd.read_csv(OUT / "agent_vs_baseline.csv").to_string(index=False))
