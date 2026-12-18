"""Tutor agent (Agentic AI bonus) - mechanism C approved by the owner.

Each step:
  1. OBSERVE  the learner state (mastery, last answers, what was already done this turn).
  2. RULES    compute the set of ALLOWED actions (deterministic guard-rails).
  3. DECIDE   the local LLM chooses ONE allowed action and gives a reason.
              If its answer is invalid, the first allowed action is used (rule fallback).
  4. ACT      the agent EXECUTES the action with the real tools (retrieval, explanation,
              question generation, topic switch). Every step is logged as a decision trace.
The agent keeps acting until it has asked the learner a question (or everything is mastered).
"""
import re

import bc_config as C
from generation.generator import explain_validated
from generation.llm import ask_llm_json, load_prompt

ACTIONS = {
    "EXPLAIN": "explain the current topic at the learner's level",
    "REEXPLAIN_FOCUSED": "explain again, focused on the question the learner just got wrong",
    "RETRIEVE_MORE_AND_EXPLAIN": "retrieve MORE lecture chunks about the missed idea and explain it simply",
    "ASK_QUESTION": "ask a quiz question at the learner's current level",
    "ASK_EASIER": "ask an easier quiz question than the current level",
    "ASK_HARDER": "ask a harder quiz question than the current level",
    "NEXT_TOPIC": "move to the weakest topic that is not mastered yet and explain it",
    "FINISH": "stop: every topic is mastered",
}
LEVELS = C.DIFFICULTIES
RULE_REASON = {
    "EXPLAIN": "the topic has not been explained yet",
    "REEXPLAIN_FOCUSED": "the last answer was wrong, so the missed idea is explained again",
    "RETRIEVE_MORE_AND_EXPLAIN": "several wrong answers in a row, so more lecture material is used",
    "ASK_QUESTION": "test the learner at the current level",
    "ASK_EASIER": "the last answer was wrong, so an easier question is asked",
    "ASK_HARDER": "one more right answer would move the learner up, so a harder question is tried",
    "NEXT_TOPIC": "this topic is mastered, so move to the weakest topic",
    "FINISH": "every topic is mastered",
}


class TutorAgent:
    def __init__(self, session, use_llm=True, max_actions_per_turn=4):
        self.s = session                      # app.tutor.TutorSession (core loop tools)
        self.use_llm = use_llm
        self.max_actions = max_actions_per_turn
        self.wrong_streak = 0
        self.last_result = None               # None, "correct" or "wrong"
        self.explained_topics = set()
        self.trace = []                       # every decision, for the notebook
        self.reasons_replaced = 0

    # ---------------- 1. observe ------------------------------------------------
    def state(self, acted_this_turn):
        p, topic = self.s.profile, self.s.profile.current_topic
        return {"topic": topic, "mastery": round(p.mastery(topic), 2), "level": p.difficulty(topic),
                "answers_on_topic": len(p.history[topic]), "last_result": self.last_result,
                "right_in_a_row": p.right_streak(topic) if self.last_result else 0,
                "one_right_answer_from_level_up": p.would_level_up(topic),
                "wrong_in_a_row": self.wrong_streak, "topic_mastered": p.is_mastered(topic),
                "topic_explained_before": topic in self.explained_topics,
                "already_explained_this_turn": any(a in ("EXPLAIN", "REEXPLAIN_FOCUSED",
                                                         "RETRIEVE_MORE_AND_EXPLAIN", "NEXT_TOPIC")
                                                   for a in acted_this_turn),
                "all_mastered": all(p.is_mastered(t) for t in p.topics)}

    # ---------------- 2. rules: which actions are allowed -----------------------
    @staticmethod
    def allowed_actions(st):
        if st["all_mastered"]:
            return ["FINISH"]
        if st["already_explained_this_turn"]:                 # teaching done -> now test it
            return ["ASK_QUESTION", "ASK_EASIER"] if st["level"] != "easy" else ["ASK_QUESTION"]
        if st["topic_mastered"]:
            return ["NEXT_TOPIC", "ASK_QUESTION"]
        if st["last_result"] == "wrong":                      # checked before "not explained yet",
            if st["wrong_in_a_row"] >= 2:                     # so a failing learner is always re-taught
                return ["RETRIEVE_MORE_AND_EXPLAIN", "REEXPLAIN_FOCUSED"]
            easier = ["ASK_EASIER"] if st["level"] != "easy" else []
            return ["REEXPLAIN_FOCUSED"] + easier + ["ASK_QUESTION"]
        if not st["topic_explained_before"]:
            return ["EXPLAIN", "ASK_QUESTION"]
        if st["one_right_answer_from_level_up"]:              # FIX-07: a harder question only when the
            return ["ASK_QUESTION", "ASK_HARDER"]             # profile would move up after one more right answer
        return ["ASK_QUESTION", "EXPLAIN"]

    # ---------------- 3a. state in plain words + rationale check (FIX-07) --------
    @staticmethod
    def describe(st):
        last = {"correct": "RIGHT", "wrong": "WRONG", None: "none yet on this topic"}[st["last_result"]]
        lines = [f"Topic: {st['topic']}. Current level: {st['level']}.",
                 f"Last answer: {last}. Wrong answers in a row: {st['wrong_in_a_row']}. "
                 f"Right answers in a row: {st['right_in_a_row']}.",
                 f"Answers on this topic: {st['answers_on_topic']}. Mastery (last 5 answers): {st['mastery']}.",
                 f"Topic mastered: {'yes' if st['topic_mastered'] else 'no'}. "
                 f"Topic explained before: {'yes' if st['topic_explained_before'] else 'no'}."]
        return "\n".join(lines)

    @staticmethod
    def reason_contradicts(reason, st):
        """A simple check that the LLM's reason does not state the opposite of the real state."""
        r = reason.lower()
        says_right = re.search(r"\b(answered|got|answer was|answers were)\b[^.]*\b(correct|right)", r) \
            and not re.search(r"\b(not|incorrect|wrong)\b", r)
        says_wrong = re.search(r"\b(wrong|incorrect|failed|struggl|mistake)", r)
        says_mastered = re.search(r"\bmaster(ed|s)\b", r) and not re.search(r"not (yet )?master", r)
        if st["last_result"] == "wrong" and says_right:
            return True
        if st["last_result"] in ("correct", None) and says_wrong and st["wrong_in_a_row"] == 0:
            return True
        return bool(says_mastered and not st["topic_mastered"])

    # ---------------- 3. decide --------------------------------------------------
    def decide(self, st, allowed):
        if len(allowed) == 1 or not self.use_llm:
            return allowed[0], "only one action allowed by the rules" if len(allowed) == 1 else "rules only", "rule"
        prompt = load_prompt("decide.txt", C.AGENT_PROMPTS_DIR).format(
            state=self.describe(st), actions="\n".join(f"- {a}: {ACTIONS[a]}" for a in allowed))
        try:
            data = ask_llm_json(prompt, temperature=0.0)
            action = str(data.get("action", "")).strip().upper()
            if action in allowed:
                reason = str(data.get("reason", ""))[:200]
                if self.reason_contradicts(reason, st):        # keep the valid action, fix the reason
                    self.reasons_replaced += 1
                    return action, f"[LLM reason contradicted the state and was replaced] {RULE_REASON[action]}", "llm"
                return action, reason, "llm"
            return allowed[0], f"LLM chose '{action}', not allowed -> rule fallback", "fallback"
        except Exception as error:
            return allowed[0], f"LLM error ({error.__class__.__name__}) -> rule fallback", "fallback"

    # ---------------- 4. act -----------------------------------------------------
    def act(self, action):
        topic = self.s.profile.current_topic
        level = self.s.profile.difficulty(topic)
        out = {}
        if action == "EXPLAIN":
            out["explanation"] = self.s.explain(topic)
        elif action == "REEXPLAIN_FOCUSED":
            out["explanation"] = self.s.explain(topic, focus=self.s.last_missed)
        elif action == "RETRIEVE_MORE_AND_EXPLAIN":                # twice the context, current level
            e = explain_validated(topic, level, focus=self.s.last_missed, k=C.CONTEXT_K * 2)
            out["explanation"] = {"topic": topic, "level": level, **e}
        elif action in ("ASK_QUESTION", "ASK_EASIER", "ASK_HARDER"):
            i = LEVELS.index(level) + {"ASK_QUESTION": 0, "ASK_EASIER": -1, "ASK_HARDER": 1}[action]
            out["question"] = self.s.ask(topic, difficulty=LEVELS[max(0, min(2, i))])
        elif action == "NEXT_TOPIC":
            p = self.s.profile
            weakest = min((t for t in p.topics if not p.is_mastered(t)), key=p.mastery)
            p.current_topic = weakest
            self.wrong_streak, self.last_result = 0, None
            out["explanation"] = self.s.explain(weakest)
        if "explanation" in out:
            self.explained_topics.add(self.s.profile.current_topic)
        return out

    # ---------------- the agent loop --------------------------------------------
    def run_until_question(self):
        """Observe -> decide -> act, repeatedly, until a question is waiting for the learner."""
        events, acted = [], []
        for _ in range(self.max_actions):
            st = self.state(acted)
            allowed = self.allowed_actions(st)
            action, reason, chosen_by = self.decide(st, allowed)
            out = self.act(action)
            event = {"state": st, "allowed": allowed, "action": action, "reason": reason,
                     "chosen_by": chosen_by, **out}
            self.trace.append({k: v for k, v in event.items() if k not in ("explanation", "question")}
                              | {"topic": self.s.profile.current_topic})
            events.append(event)
            acted.append(action)
            if action == "FINISH" or "question" in out:
                break
        return events

    def receive_answer(self, choice):
        """Grade the learner's answer with the core loop and remember the result."""
        result = self.s.answer(choice, follow_next_step=False)   # the agent decides when to switch topic
        self.last_result = "correct" if result["correct"] else "wrong"
        self.wrong_streak = 0 if result["correct"] else self.wrong_streak + 1
        return result
