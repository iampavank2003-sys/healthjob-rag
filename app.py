"""Step 4: Streamlit web app for the healthcare job-matching assistant (agent mode and standard RAG)."""
import os
import streamlit as st

# On Streamlit Cloud the key comes from Secrets; locally from the environment variable
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

# Build the vector database on first run (the chroma_db folder is not stored on GitHub)
if not os.path.exists("chroma_db"):
    import ingest  # noqa: F401  (running this file builds the database)

from agent import AgentError, AgentRun
from search import retrieve
from generate import answer

AGENT, STANDARD = "Agent", "Standard RAG"

st.set_page_config(page_title="Healthcare Job Matcher", page_icon="🩺")
st.title("🩺 Healthcare Job Matcher")
st.caption("Finds matching job postings in a vector database and explains the fit using only those postings. Sample dataset.")

mode = st.radio(
    "Mode", [AGENT, STANDARD], horizontal=True,
    help="Agent: the AI chooses its own searches, can ask you a question, and checks every requirement. "
         "Standard RAG: one search, then one explanation.",
)
profile = st.text_area("Describe the candidate", "ICU nurse with 3 years of ventilator experience", height=100)


def run_agent(step):
    """Run the agent until it finishes or needs an answer, showing each decision as it happens."""
    run = st.session_state.agent_run
    with st.status("The agent is working...", expanded=True) as status:
        run.on_step = status.write
        try:
            step(run)
            status.update(label="Done", state="complete")
        except Exception as e:
            status.update(label="Stopped", state="error")
            st.session_state.agent_run = None
            st.session_state.agent_error = (
                str(e) if isinstance(e, AgentError)
                else f"The AI service is busy or unavailable. Try again in a minute. ({type(e).__name__})"
            )
        finally:
            run.on_step = None
    st.rerun()  # redraw the page from the saved run


def show_result(run):
    st.subheader("Recommended jobs")
    st.write(run.result["summary"])
    for m in run.result["matches"]:
        total = len(m["shown"]) + len(m["not_shown"])
        with st.container(border=True):
            st.markdown(f"**{m['title']}** ({m['city']})")
            st.caption(f"{len(m['shown'])} of {total} requirements shown in the profile")
            st.write(m["reason"])
            for c in m["shown"]:
                st.markdown(f"✅ {c['requirement']}: “{c['evidence']}”")
            for requirement in m["not_shown"]:
                st.markdown(f"❔ {requirement}: not mentioned")


if mode == AGENT:
    if st.button("Find matches", type="primary") and profile.strip():
        st.session_state.agent_error = None
        st.session_state.agent_run = AgentRun(profile.strip())
        run_agent(lambda run: run.advance())

    if st.session_state.get("agent_error"):
        st.error(st.session_state.agent_error)

    run = st.session_state.get("agent_run")
    if run:
        with st.expander("What the agent did", expanded=run.result is None):
            for line in run.trace:
                st.write(line)
        if run.question:
            with st.form("reply", clear_on_submit=True):
                reply = st.text_input(run.question)
                send, skip = st.columns(2)
                sent = send.form_submit_button("Send answer", type="primary")
                skipped = skip.form_submit_button("Skip question")
            if skipped or (sent and reply.strip()):
                run_agent(lambda run: run.reply("" if skipped else reply))
        elif run.result:
            show_result(run)
else:
    col1, col2 = st.columns(2)
    version = col1.selectbox("Prompt version", ["v1", "v2"], help="v1: explain fit. v2: rank and list missing requirements.")
    k = col2.slider("Jobs to retrieve", 1, 5, 3)

    if st.button("Find matches", type="primary") and profile.strip():
        with st.spinner("Searching jobs..."):
            jobs = retrieve(profile, k)
        st.subheader("Retrieved jobs")
        for j in jobs:
            st.write(f"**{j['title']}** ({j['city']}), distance {j['distance']:.3f}")
        with st.spinner("Generating explanation..."):
            try:
                st.subheader("AI explanation")
                st.write(answer(profile, version, k))
            except Exception as e:
                st.error(f"The AI service is busy or unavailable. Try again in a minute. ({type(e).__name__})")
