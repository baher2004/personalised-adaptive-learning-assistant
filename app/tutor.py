"""One learning session = the core loop: retrieve -> explain -> ask -> grade -> adapt.

Used by the Streamlit app, the end-to-end tests and the master notebook, so the loop is
written once. It only calls the shared contract functions of Parts A and B.
"""
from generation.context import context_for_question, learning_topics
from generation.generator import (QuestionGenerationError, explain_validated,
                                  generate_question, grade_answer)
from learner.profile import LearnerProfile


class TutorSession:
    def __init__(self, topics=None):
        self.profile = LearnerProfile(topics or learning_topics())
        self.used_focus = {t: [] for t in self.profile.topics}   # chunks already used for questions
        self.asked = {t: [] for t in self.profile.topics}        # question texts already asked
        self.question = None
        self.question_chunks = []
        self.last_missed = None                                  # text of the last wrong question
        self.log = []                                            # what happened, for the notebook

    # 1. explain ---------------------------------------------------------------
    def explain(self, topic=None, focus=None):
        """Explain the topic at the learner's current level. focus = a missed question."""
        topic = topic or self.profile.current_topic
        self.profile.current_topic = topic
        level = self.profile.difficulty(topic)
        e = explain_validated(topic, level, focus=focus)        # checked citations + level format
        self.log.append({"event": "explain", "topic": topic, "level": level, "focused": bool(focus),
                         "status": e["status"], "attempts": e["attempts"]})
        return {"topic": topic, "level": level, **e}

    # 2. ask -------------------------------------------------------------------
    def ask(self, topic=None, difficulty=None, tries=3):
        """Generate a validated question; if one context fails, rotate to the next chunk."""
        topic = topic or self.profile.current_topic
        self.profile.current_topic = topic
        difficulty = difficulty or self.profile.difficulty(topic)
        last_error = None
        for _ in range(tries):
            focus_id, chunks = context_for_question(topic, self.used_focus[topic])
            self.used_focus[topic].append(focus_id)
            try:
                q = generate_question(chunks, difficulty, avoid=self.asked[topic])
            except QuestionGenerationError as error:
                last_error = error
                continue
            self.question, self.question_chunks = q, chunks
            self.asked[topic].append(q["question"])
            self.log.append({"event": "ask", "topic": topic, "difficulty": difficulty,
                             "attempts": q["attempts"]})
            return q
        raise QuestionGenerationError(f"could not make a valid question for {topic}: {last_error}")

    # 3. grade + 4. adapt ------------------------------------------------------
    def answer(self, choice, follow_next_step=True):
        """Grade the learner's choice, update the profile and return the next step.

        follow_next_step=True: the core loop moves to the topic chosen by the profile rules.
        The tutor agent passes False because it decides about topic changes itself.
        """
        q = self.question
        result = grade_answer(q, choice, chunks=self.question_chunks)
        self.profile.update(q["topic"], result["correct"])
        self.last_missed = None if result["correct"] else q["question"]
        step = self.profile.next_step()
        if follow_next_step:
            self.profile.current_topic = step["topic"]
        self.log.append({"event": "answer", "topic": q["topic"], "difficulty": q["difficulty"],
                         "correct": result["correct"], "next": step})
        self.question = None
        return {**result, "next_step": step}
