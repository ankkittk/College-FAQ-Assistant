"""
capstone_streamlit.py — College FAQ Assistant
Run: streamlit run capstone_streamlit.py
"""
import uuid
import streamlit as st
from agent import load_resources, make_nodes, build_graph, ask as agent_ask

st.set_page_config(page_title="College FAQ Assistant", page_icon="🎓", layout="centered")

@st.cache_resource
def get_agent():
    llm, embedder, collection = load_resources()
    nodes = make_nodes(llm, embedder, collection)
    app   = build_graph(nodes)
    return app, collection

try:
    app, collection = get_agent()
    agent_ready = True
except Exception as e:
    agent_ready   = False
    startup_error = str(e)

if "messages"  not in st.session_state: st.session_state.messages  = []
if "thread_id" not in st.session_state: st.session_state.thread_id = str(uuid.uuid4())[:8]

with st.sidebar:
    st.header("🎓 College FAQ Assistant")
    if agent_ready:
        st.success(f"✅ {collection.count()} documents loaded")
    else:
        st.error("Agent failed to start")
    st.write(f"**Session:** `{st.session_state.thread_id}`")
    st.divider()
    st.write("**Topics covered:**")
    for t in [
        "Attendance Policy", "Examination Schedule & Hall Tickets",
        "Grading System & CGPA", "Arrears & Supplementary Exams",
        "Library Rules & Borrowing", "Fee Payment & Dues",
        "Scholarships & Fee Waivers", "Dress Code & ID Cards",
        "College Timings & Holidays", "Mobile Phones & Campus Behaviour",
        "Grievance & Complaints", "Canteen & Campus Facilities",
    ]:
        st.write(f"• {t}")
    st.divider()
    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages  = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()

st.title("🎓 College FAQ Assistant")
st.caption("LangGraph + ChromaDB + Groq | Ask anything about college rules")

if not agent_ready:
    st.error(f"❌ Agent failed to start: {startup_error}\n\nCheck GROQ_API_KEY in your .env file.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Ask a question about college rules..."):
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent_ask(app, question=prompt, thread_id=st.session_state.thread_id)
        answer = result.get("final_answer", "Sorry, I could not generate an answer.")
        st.write(answer)
        faith   = result.get("faithfulness", 0.0)
        sources = result.get("sources", [])
        route   = result.get("route", "")
        with st.expander("🔍 Agent trace", expanded=False):
            col1, col2, col3 = st.columns(3)
            col1.metric("Route", route)
            col2.metric("Faithfulness", f"{faith:.2f}")
            col3.metric("Retries", result.get("eval_retries", 0))
            if sources:
                st.write("**Sources:**")
                for s in sources: st.write(f"• {s}")
    st.session_state.messages.append({"role": "user",      "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer})
