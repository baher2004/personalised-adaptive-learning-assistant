"""Adaptive Learning Assistant - Streamlit app (Part C).

Run from the project folder:   streamlit run app/streamlit_app.py
Needs a GPU for the model in bc_config.GEN_MODEL (Qwen2.5-1.5B-Instruct). Run it in Google Colab
(see README, "Run the app in Colab"); a laptop without a GPU shows an error instead of running the model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root

import streamlit as st

import bc_config as C
from app.tutor import TutorSession
from generation.generator import QuestionGenerationError
from generation.llm import llm_is_available

st.set_page_config(page_title="Adaptive Learning Assistant", page_icon="📘", layout="wide")


def session() -> TutorSession:
    if "tutor" not in st.session_state:
        st.session_state.tutor = TutorSession()
        st.session_state.explanation = None
        st.session_state.feedback = None
        st.session_state.agent = None
        st.session_state.agent_events = []
    return st.session_state.tutor


def show_sources(chunks):
    with st.expander("📄 Sources cited in this explanation (lecture file and page)"):
        for c in chunks:
            st.markdown(f"**{c['source']} — page {c['page']}** · chunk {c['chunk_id']} · topic *{c['topic']}*")
            st.caption(c["text"])


tutor = session()

# ---------------- sidebar: progress per topic + reset + mode ----------------------
with st.sidebar:
    st.header("Your progress")
    for topic, info in tutor.profile.to_dict()["topics"].items():
        st.write(f"**{topic}** — {info['difficulty']}" + (" ✅" if info["mastered"] else ""))
        st.progress(info["mastery"], text=f"mastery {info['mastery']:.2f} · {info['attempts']} answers")
    mode = st.radio("Tutor mode", ["Core loop", "Tutor agent (bonus)"])
    if st.button("🔄 Reset profile"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

st.title("📘 Adaptive Learning Assistant — NLP course")
if not llm_is_available():
    st.error(f"No GPU found for {C.GEN_MODEL}. Run this app in Google Colab with a GPU runtime (see README).")
    st.stop()

# ---------------- core loop mode -------------------------------------------------
if mode == "Core loop":
    topics = tutor.profile.topics
    topic = st.selectbox("Choose a topic", topics, index=topics.index(tutor.profile.current_topic))
    level = tutor.profile.difficulty(topic)
    st.caption(f"Current level for this topic: **{level}**")

    col1, col2 = st.columns(2)
    if col1.button("📖 Explain this topic"):
        with st.spinner("Retrieving lecture chunks and writing an explanation..."):
            st.session_state.explanation = tutor.explain(topic)
            st.session_state.feedback = None
    if col2.button("❓ Ask me a question"):
        with st.spinner("Generating and checking a question..."):
            try:
                tutor.ask(topic)
                st.session_state.feedback = None
            except QuestionGenerationError as error:
                st.error(f"Could not create a valid question, please try again. ({error})")

    if st.session_state.explanation:
        e = st.session_state.explanation
        st.subheader(f"Explanation — {e['topic']} ({e['level']})")
        st.write(e["text"])
        show_sources(e.get("cited") or e["chunks"])

    q = tutor.question
    if q:
        st.subheader(f"Question ({q['difficulty']})")
        if not q.get("checks", {}).get("difficulty_confirmed", True):
            st.caption("Note: this question is valid, but its wording did not match the requested level.")
        choice = st.radio(q["question"], range(4), format_func=lambda i: q["options"][i], index=None)
        if st.button("Submit answer", disabled=choice is None):
            with st.spinner("Grading..."):
                result = tutor.answer(choice)
            st.session_state.feedback = result
            if result["next_step"]["reexplain"]:
                with st.spinner("You found this hard - re-explaining more simply..."):
                    st.session_state.explanation = tutor.explain(result["next_step"]["topic"],
                                                                 focus=tutor.last_missed)
            st.rerun()

    if st.session_state.feedback:
        f = st.session_state.feedback
        (st.success if f["correct"] else st.warning)(f["feedback"])
        step = f["next_step"]
        st.info(f"Next step: **{step['topic']}** at **{step['difficulty']}** level — {step['reason']}")

# ---------------- agent mode (bonus) ----------------------------------------------
else:
    from agent.tutor_agent import TutorAgent
    if st.session_state.agent is None:
        st.session_state.agent = TutorAgent(tutor)
    agent = st.session_state.agent
    st.caption("The agent looks at your profile, chooses the next learning action itself "
               "(from the actions the rules allow) and carries it out.")
    if tutor.question is None and st.button("▶ Let the tutor agent decide the next action"):
        with st.spinner("Agent is deciding and acting..."):
            st.session_state.agent_events = agent.run_until_question()
    for ev in st.session_state.agent_events:
        st.markdown(f"**Agent action:** `{ev['action']}` — _{ev['reason']}_ "
                    f"({'LLM choice' if ev['chosen_by'] == 'llm' else 'rule fallback'})")
        if ev.get("explanation"):
            st.write(ev["explanation"]["text"])
            show_sources(ev["explanation"].get("cited") or ev["explanation"]["chunks"])
    q = tutor.question
    if q:
        st.subheader(f"Question ({q['difficulty']}) — {q['topic']}")
        if not q.get("checks", {}).get("difficulty_confirmed", True):
            st.caption("Note: this question is valid, but its wording did not match the requested level.")
        choice = st.radio(q["question"], range(4), format_func=lambda i: q["options"][i], index=None)
        if st.button("Submit answer", disabled=choice is None):
            with st.spinner("Grading..."):
                st.session_state.feedback = agent.receive_answer(choice)
            st.session_state.agent_events = []
            st.rerun()
    if st.session_state.feedback:
        f = st.session_state.feedback
        (st.success if f["correct"] else st.warning)(f["feedback"])
