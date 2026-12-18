"""End-to-end system tests with the REAL retriever and the REAL local LLM (Part C).

Run from the project folder:   python scripts/run_e2e.py
Writes eval/partC/e2e_tests.md
"""
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bc_config as C
from app.tutor import TutorSession
from generation import generator
from generation.generator import QuestionGenerationError
from generation.llm import llm_is_available

results = []
assert llm_is_available(), "needs a GPU: run in Google Colab (see README)"


def scenario(name):
    def wrap(fn):
        start = time.time()
        try:
            ok, detail = fn()
        except Exception as error:                       # a crash is a failed scenario
            ok, detail = False, f"crashed: {error!r}"
        results.append((name, "PASS" if ok else "FAIL", round(time.time() - start), detail))
        print(results[-1], flush=True)
        return fn
    return wrap


@scenario("1. Every learning topic retrieves lecture chunks and gets a checked, cited explanation")
def every_topic():
    s = TutorSession()
    details, ok = [], True
    for topic in s.profile.topics:
        e = s.explain(topic)
        ok &= len(e["chunks"]) > 0 and all(c["topic"] == topic for c in e["chunks"]) and e["status"] != "fallback"
        details.append(f"{topic}: {e['status']}, {e['report']['cited_chunks']} cited, {e['report']['words']} words")
    return ok, "; ".join(details)


@scenario("2. Right answers raise the difficulty one step at a time (easy -> medium -> hard, no jump)")
def right_answers():
    s = TutorSession()
    topic = s.profile.topics[2]
    seen = []
    for _ in range(4):
        q = s.ask(topic)
        seen.append(q["difficulty"])
        r = s.answer(q["correct_index"])
    seen.append(r["next_step"]["difficulty"] + " (next)")
    return seen[:4] == ["easy", "easy", "medium", "medium"] and seen[4].startswith("hard"), \
        f"difficulties: {seen}; reason: {r['next_step']['reason']}"


@scenario("3. Two wrong answers in a row lower the level and trigger a focused re-explanation")
def wrong_answers():
    s = TutorSession()
    topic = s.profile.topics[1]
    for _ in range(2):                                   # 2 right -> medium
        q = s.ask(topic)
        s.answer(q["correct_index"])
    before = s.profile.difficulty(topic)
    for _ in range(2):                                   # 2 wrong in a row -> back to easy
        q = s.ask(topic)
        r = s.answer((q["correct_index"] + 1) % 4)
    step = r["next_step"]
    e = s.explain(topic, focus=s.last_missed) if step["reexplain"] else None
    ok = before == "medium" and step["difficulty"] == "easy" and step["reexplain"] and e is not None
    return ok, (f"level before: {before}; after 2 wrong: {step['difficulty']}, re-explain={step['reexplain']}, "
                f"re-explanation status: {e['status'] if e else '-'}")


@scenario("4. Reset clears the profile")
def reset():
    s = TutorSession()
    s.profile.update(s.profile.topics[0], True)
    s = TutorSession()                                   # the app's Reset button creates a new session
    return all(v["attempts"] == 0 for v in s.profile.to_dict()["topics"].values()), "all topics back to 0 attempts"


@scenario("5. Bad model output gives a clear error, not a crash")
def bad_output():
    original = generator.ask_llm_json
    generator.ask_llm_json = lambda *a, **k: {"question": "?", "options": ["only one"]}
    try:
        TutorSession().ask(C.LEARNING_TOPICS[0])
        return False, "an invalid question was accepted"
    except QuestionGenerationError as error:
        return True, f"rejected with QuestionGenerationError: {str(error)[:90]}..."
    finally:
        generator.ask_llm_json = original


@scenario("6. Feedback never contradicts the grade (one right and one wrong answer)")
def feedback_consistency():
    from generation.validation import feedback_contradicts
    s = TutorSession()
    out = []
    for kind in ("right", "wrong"):
        q = s.ask(C.LEARNING_TOPICS[0])
        choice = q["correct_index"] if kind == "right" else (q["correct_index"] + 1) % 4
        r = s.answer(choice)
        bad = r["correct"] != (kind == "right") or feedback_contradicts(r["feedback_body"], r["correct"])
        out.append((kind, r["feedback_source"], bad))
    return not any(b for *_, b in out), "; ".join(f"{k}: source={src}, contradiction={b}" for k, src, b in out)


@scenario("7. Streamlit app starts without errors")
def app_starts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    return not at.exception, f"title: {at.title[0].value if at.title else '?'}; exceptions: {len(at.exception)}"


if __name__ == "__main__":
    C.EVAL_C_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# End-to-end test results\n",
             f"Run: {datetime.now():%Y-%m-%d %H:%M} · retriever: Part A real BM25 (45_10) · model: {C.GEN_MODEL}\n",
             "| Scenario | Result | Seconds | Detail |", "|---|---|---|---|"]
    lines += [f"| {n} | {r} | {t} | {d} |" for n, r, t, d in results]
    lines.append(f"\n**{sum(r == 'PASS' for _, r, _, _ in results)} / {len(results)} passed**")
    (C.EVAL_C_DIR / "e2e_tests.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
