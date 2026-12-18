"""Click through the real Streamlit app with Streamlit's own test tool (AppTest).

Uses the real lecture chunks (Part A retriever) and the real LLM, so it needs a GPU (Colab).
It does what a student does: choose a topic, Explain, Ask, answer WRONG on purpose,
read the feedback and the re-explanation, then let the tutor agent take one turn.
Writes eval/partC/app_walkthrough.md.
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest

import bc_config as C

TOPIC = "Text representation"
lines = [f"# Streamlit app walkthrough (real lectures, {C.GEN_MODEL})\n",
         f"Run: {datetime.now():%Y-%m-%d %H:%M} (Colab clock)\n"]


def log(title, text):
    lines.append(f"## {title}\n\n{text}\n")
    print(f"--- {title}\n{text}\n")


def radio(at, label):
    return next(r for r in at.radio if r.label == label)


def button(at, start):
    return next(b for b in at.button if b.label.startswith(start))


at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=900).run()
log("1. App opened", f"title: {at.title[0].value} · exceptions: {len(at.exception)}")

at.selectbox[0].set_value(TOPIC).run()
button(at, "📖").click().run()
explanation = at.session_state["explanation"]
log("2. Explain (core loop)", f"level: {explanation['level']}\n\n{explanation['text']}\n\n"
    f"sources: " + "; ".join(f"{c['source']} p.{c['page']}" for c in explanation["chunks"]))

for attempt in range(3):                                   # a question can fail validation: ask again
    button(at, "❓").click().run()
    q = at.session_state["tutor"].question
    if q:
        break
    log(f"3. Ask a question (try {attempt + 1}) - no valid question", at.error[0].value if at.error else "")
log("3. Ask a question", f"[{q['difficulty']}] {q['question']}\n\n" +
    "\n".join(f"- {i}) {o}" for i, o in enumerate(q["options"])) + f"\n\nkey: {q['correct_index']}")

wrong = (q["correct_index"] + 1) % 4                      # answer wrong on purpose
radio(at, q["question"]).set_value(wrong).run()
button(at, "Submit").click().run()
feedback = at.session_state["feedback"]
log("4. Answer wrong -> feedback and next step",
    f"chosen: {q['options'][wrong]}\n\ncorrect: {feedback['correct']}\n\n{feedback['feedback']}\n\n"
    f"next step: {feedback['next_step']}")
if feedback["next_step"]["reexplain"]:
    e = at.session_state["explanation"]
    log("5. Automatic focused re-explanation", f"level: {e['level']}\n\n{e['text']}")

radio(at, "Tutor mode").set_value("Tutor agent (bonus)").run()
button(at, "▶").click().run()
events = at.session_state["agent_events"]
log("6. Tutor agent turn", "\n".join(f"- {ev['action']} ({ev['chosen_by']}): {ev['reason']}" for ev in events)
    + (f"\n\nquestion: {at.session_state['tutor'].question['question']}" if at.session_state["tutor"].question else ""))

log("Result", f"exceptions during the whole walkthrough: {len(at.exception)}")
C.EVAL_C_DIR.mkdir(parents=True, exist_ok=True)
(C.EVAL_C_DIR / "app_walkthrough.md").write_text("\n".join(lines), encoding="utf-8")
