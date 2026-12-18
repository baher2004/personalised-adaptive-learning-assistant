"""Learner profile and adaptation rules (Part B).

mastery(topic) = share of correct answers in the last 5 answers of that topic (unchanged).

Difficulty moves ONE step at a time (corrected rule, FIX-01):
    every topic starts at easy
    UP one level   (easy -> medium -> hard): 2 right answers in a row at the current level
                                             AND mastery >= 0.6
    DOWN one level (hard -> medium -> easy): 2 wrong answers in a row at the current level
    re-explain     : after 2 wrong answers in a row, or after a wrong answer at easy level
    mastered       : 2 right answers in a row at HARD level AND mastery >= 0.75 -> next topic

Why these numbers:
  - 2 in a row: one lucky guess (25% chance with 4 options) is not enough evidence to go up,
    and one slip is not enough to go down. Two in a row by luck happens only 1/16 of the time.
  - mastery >= 0.6 (3 of the last 5): the learner is right more often than wrong overall.
  - 0.75 for mastery is kept from the original plan.
The level is recomputed from the answer history every time, so saving/loading stays simple
and the level can never skip a step (easy -> hard needs at least 4 right answers).
"""
import json

import bc_config as C

LEVELS = C.DIFFICULTIES                      # ["easy", "medium", "hard"]


class LearnerProfile:
    def __init__(self, topics, current_topic=None):
        self.topics = list(topics)
        self.history = {t: [] for t in self.topics}   # list of True/False per topic
        self.current_topic = current_topic or self.topics[0]

    # ---- the contract -------------------------------------------------------
    def update(self, topic, correct):
        self.history.setdefault(topic, []).append(bool(correct))
        self.current_topic = topic

    def next_step(self):
        """Return {"topic", "difficulty", "reexplain", "reason"}."""
        topic = self.current_topic
        if self.is_mastered(topic):
            remaining = [t for t in self.topics if not self.is_mastered(t)]
            if not remaining:
                return {"topic": topic, "difficulty": "hard", "reexplain": False,
                        "reason": "all topics mastered - keep practising at hard level"}
            nxt = remaining[0]
            return {"topic": nxt, "difficulty": self.difficulty(nxt), "reexplain": False,
                    "reason": f"'{topic}' mastered -> move to '{nxt}' (starts at {self.difficulty(nxt)})"}
        level, why, _ = self._walk(topic)
        return {"topic": topic, "difficulty": level, "reexplain": self.needs_reexplain(topic),
                "reason": f"mastery {self.mastery(topic):.2f}; {why}"}

    def to_dict(self):
        return {"current_topic": self.current_topic,
                "topics": {t: {"attempts": len(self.history[t]),
                               "mastery": round(self.mastery(t), 2),
                               "difficulty": self.difficulty(t),
                               "mastered": self.is_mastered(t)} for t in self.topics}}

    # ---- the rules ----------------------------------------------------------
    def mastery(self, topic):
        last = self.history.get(topic, [])[-C.WINDOW:]
        return sum(last) / len(last) if last else 0.0

    def _walk(self, topic):
        """Replay the answers of a topic and apply the step rules.

        Returns (level, reason, right answers in a row given while the level was already hard).
        """
        level, right_run, wrong_run, hard_run, why = 0, 0, 0, 0, "new topic starts at easy"
        answers = self.history.get(topic, [])
        for i, correct in enumerate(answers):
            hard_run = hard_run + 1 if (correct and level == 2) else 0
            right_run, wrong_run = (right_run + 1, 0) if correct else (0, wrong_run + 1)
            window = answers[max(0, i + 1 - C.WINDOW): i + 1]
            mastery = sum(window) / len(window)
            if right_run >= C.STEP_STREAK and mastery >= C.PROMOTE_MIN_MASTERY and level < 2:
                level, right_run, why = level + 1, 0, f"{C.STEP_STREAK} right in a row -> up to {LEVELS[level + 1]}"
            elif wrong_run >= C.STEP_STREAK and level > 0:
                level, wrong_run, why = level - 1, 0, f"{C.STEP_STREAK} wrong in a row -> down to {LEVELS[level - 1]}"
            elif i == len(answers) - 1:
                why = f"stay at {LEVELS[level]} (needs {C.STEP_STREAK} in a row to change)"
        return LEVELS[level], why, hard_run

    def difficulty(self, topic):
        return self._walk(topic)[0]

    def right_streak(self, topic):
        """Right answers in a row at the end of the history (used by the agent's rules)."""
        n = 0
        for correct in reversed(self.history.get(topic, [])):
            if not correct:
                break
            n += 1
        return n

    def would_level_up(self, topic):
        """True if ONE more right answer would move the learner up a level (used by the agent)."""
        h = self.history.get(topic, [])
        if len(h) < 2 or not h[-1] or self.difficulty(topic) == "hard":
            return False
        trial = LearnerProfile(self.topics)
        trial.history[topic] = h + [True]
        return LEVELS.index(trial.difficulty(topic)) > LEVELS.index(self.difficulty(topic))

    def needs_reexplain(self, topic):
        """Re-explain after 2 wrong answers in a row, or after a wrong answer at easy level."""
        h = self.history.get(topic, [])
        if not h or h[-1]:
            return False
        two_wrong = len(h) >= 2 and not h[-2]
        return two_wrong or self.difficulty(topic) == "easy"

    def is_mastered(self, topic):
        """2 right answers in a row AT HARD level, and mastery (last 5) >= 0.75."""
        _, _, hard_run = self._walk(topic)
        return hard_run >= C.STEP_STREAK and self.mastery(topic) >= C.MASTERED_FROM

    # ---- saving (one JSON file per session; no database) --------------------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"topics": self.topics, "history": self.history,
                       "current_topic": self.current_topic}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        profile = cls(data["topics"], data["current_topic"])
        profile.history = data["history"]
        return profile
