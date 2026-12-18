"""The agent's guard-rail rules: hand-written learner states and the actions that must be allowed."""
import pytest

from agent.tutor_agent import TutorAgent

BASE = {"topic": "NLP pipeline", "mastery": 0.0, "level": "easy", "answers_on_topic": 0,
        "last_result": None, "wrong_in_a_row": 0, "right_in_a_row": 0,
        "one_right_answer_from_level_up": False, "topic_mastered": False,
        "topic_explained_before": False, "already_explained_this_turn": False, "all_mastered": False}

CASES = [
    ("new topic: explain or test first", {}, ["EXPLAIN", "ASK_QUESTION"]),
    ("one wrong answer", {"topic_explained_before": True, "last_result": "wrong", "wrong_in_a_row": 1,
                          "level": "medium"}, ["REEXPLAIN_FOCUSED", "ASK_EASIER", "ASK_QUESTION"]),
    ("keeps failing: must re-teach", {"topic_explained_before": True, "last_result": "wrong",
                                      "wrong_in_a_row": 2}, ["RETRIEVE_MORE_AND_EXPLAIN", "REEXPLAIN_FOCUSED"]),
    ("one wrong answer at easy: no easier question exists", {"topic_explained_before": True,
                                    "last_result": "wrong", "wrong_in_a_row": 1}, ["REEXPLAIN_FOCUSED", "ASK_QUESTION"]),
    ("one right answer from level-up: same or harder", {"topic_explained_before": True, "last_result": "correct",
                                    "level": "easy", "mastery": 0.67, "one_right_answer_from_level_up": True},
     ["ASK_QUESTION", "ASK_HARDER"]),
    ("right, but not enough evidence: no harder question", {"topic_explained_before": True,
                                    "last_result": "correct", "mastery": 1.0, "right_in_a_row": 1},
     ["ASK_QUESTION", "EXPLAIN"]),
    ("topic mastered: move on or keep testing", {"topic_explained_before": True, "topic_mastered": True,
                                            "level": "hard", "mastery": 1.0}, ["NEXT_TOPIC", "ASK_QUESTION"]),
    ("just explained: now test", {"already_explained_this_turn": True, "level": "medium"},
     ["ASK_QUESTION", "ASK_EASIER"]),
    ("everything mastered", {"all_mastered": True}, ["FINISH"]),
]


@pytest.mark.parametrize("name,change,expected", CASES, ids=[c[0] for c in CASES])
def test_allowed_actions(name, change, expected):
    assert TutorAgent.allowed_actions({**BASE, **change}) == expected


def test_failing_learner_cannot_just_get_more_questions():
    allowed = TutorAgent.allowed_actions({**BASE, "topic_explained_before": True,
                                          "last_result": "wrong", "wrong_in_a_row": 3})
    assert not any(a.startswith("ASK") for a in allowed)


def test_failing_learner_is_retaught_even_if_never_explained():
    # found in the Colab run: the agent asked first, the learner failed twice, and the topic was never explained
    allowed = TutorAgent.allowed_actions({**BASE, "topic_explained_before": False,
                                          "last_result": "wrong", "wrong_in_a_row": 2})
    assert "ASK_QUESTION" not in allowed and "REEXPLAIN_FOCUSED" in allowed


# ---------- rationale check (FIX-07) ----------------------------------------------
@pytest.mark.parametrize("reason,change,bad", [
    ("The student has answered correctly once.", {"last_result": "wrong", "wrong_in_a_row": 1}, True),
    ("The student got it wrong, so explain again.", {"last_result": "wrong", "wrong_in_a_row": 1}, False),
    ("The topic is mastered, move on.", {"topic_mastered": False}, True),
    ("The student is struggling.", {"last_result": "correct"}, True),
    ("New topic, explain it first.", {}, False),
])
def test_reason_contradiction(reason, change, bad):
    assert TutorAgent.reason_contradicts(reason, {**BASE, **change}) == bad


# ---------- every action is really executed (fake tools, no LLM) -------------------
class FakeSession:
    def __init__(self):
        from learner.profile import LearnerProfile
        import bc_config as C
        self.profile = LearnerProfile(C.LEARNING_TOPICS)
        self.last_missed, self.question, self.calls = "missed?", None, []

    def explain(self, topic, focus=None):
        self.calls.append(("explain", topic, focus))
        return {"topic": topic, "text": "x", "chunks": []}

    def ask(self, topic, difficulty=None):
        self.calls.append(("ask", topic, difficulty))
        self.question = {"topic": topic, "difficulty": difficulty}
        return self.question


@pytest.mark.parametrize("action,expected_call", [
    ("EXPLAIN", ("explain", None)), ("REEXPLAIN_FOCUSED", ("explain", "missed?")),
    ("ASK_QUESTION", ("ask", "easy")), ("ASK_EASIER", ("ask", "easy")), ("ASK_HARDER", ("ask", "medium")),
    ("NEXT_TOPIC", ("explain", None)),
])
def test_every_action_is_executed(action, expected_call):
    s = FakeSession()
    TutorAgent(s, use_llm=False).act(action)
    assert (s.calls[0][0], s.calls[0][2]) == expected_call


def test_retrieve_more_uses_twice_the_chunks(monkeypatch):
    import agent.tutor_agent as A
    seen = {}
    monkeypatch.setattr(A, "explain_validated", lambda topic, level, focus=None, k=None: seen.update(k=k) or
                        {"text": "x", "chunks": []})
    TutorAgent(FakeSession(), use_llm=False).act("RETRIEVE_MORE_AND_EXPLAIN")
    assert seen["k"] == 2 * A.C.CONTEXT_K


def test_finish_when_everything_is_mastered():
    s = FakeSession()
    for t in s.profile.topics:
        s.profile.history[t] = [True] * 6
    events = TutorAgent(s, use_llm=False).run_until_question()
    assert [e["action"] for e in events] == ["FINISH"]


def test_agent_evaluation_records_a_question_failure_instead_of_crashing(monkeypatch):
    import scripts.eval_agent as ev
    from generation.generator import QuestionGenerationError

    class Broken:
        def __init__(self, session):
            self.s, self.trace, self.reasons_replaced = session, [], 0

        def run_until_question(self):
            raise QuestionGenerationError("no valid question: format: options")

    class Session:
        class profile:
            current_topic = "T"

    monkeypatch.setattr(ev, "TutorAgent", Broken)
    monkeypatch.setattr(ev, "TutorSession", Session)
    turns, trace, replaced = ev.run_agent("x", [True, True])
    assert len(turns) == 1 and turns[0]["actions"] == ["NO_VALID_QUESTION"] and "format" in turns[0]["error"]

    row = [r for r in ev.summarise(turns, "agent") if r["learner"] == "x"] if "x" in ev.LEARNERS else []
    ev_rows = ev.summarise([{**turns[0], "learner": next(iter(ev.LEARNERS))}], "agent")
    assert ev_rows[0]["turns"] == 0 and ev_rows[0]["turns_without_a_valid_question"] == 1
