"""
agent.py
College FAQ Assistant — LangGraph Agentic AI Capstone Project

Architecture:
  User → memory_node → router_node
       → retrieval_node / tool_node / skip_node
       → generate_node → eval_node → save_node → END

FIX: In newer LangGraph versions "answer" is a reserved internal key.
     The node is named "generate" and the state field is "final_answer".

Author : ANKITT KUSHARY
Course : Agentic AI Hands-On Course | Dr. Kanthi Kiran Sirra
"""

import os
import json
import datetime
from typing import TypedDict, List

from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES       = 2
KB_PATH                = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb.json")


# ─────────────────────────────────────────────
# Part 2 — State Design
# ─────────────────────────────────────────────

class CapstoneState(TypedDict):
    question:      str
    messages:      List[dict]
    route:         str
    retrieved:     str
    sources:       List[str]
    tool_result:   str
    final_answer:  str        # NOTE: "answer" is reserved in LangGraph → use final_answer
    faithfulness:  float
    eval_retries:  int


# ─────────────────────────────────────────────
# One-time model + KB initialisation
# ─────────────────────────────────────────────

def load_resources():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    with open(KB_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    client = chromadb.Client()
    try:
        client.delete_collection("college_faq_kb")
    except Exception:
        pass
    collection = client.create_collection("college_faq_kb")

    texts      = [d["text"]  for d in documents]
    ids        = [d["id"]    for d in documents]
    embeddings = embedder.encode(texts).tolist()

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=[{"topic": d["topic"]} for d in documents]
    )

    print(f"Knowledge base ready: {collection.count()} documents loaded.")
    for d in documents:
        print(f"  • {d['topic']}")

    return llm, embedder, collection


# ─────────────────────────────────────────────
# Part 3 — Node Functions
# ─────────────────────────────────────────────

def make_nodes(llm, embedder, collection):

    # ── Node 1: Memory ────────────────────────────────────
    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}

    # ── Node 2: Router ────────────────────────────────────
    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent   = "; ".join(
            f"{m['role']}: {m['content'][:60]}"
            for m in messages[-3:-1]
        ) or "none"

        prompt = f"""You are a router for a College FAQ Assistant chatbot.

Available routes:
- retrieve     : search the knowledge base for questions about college rules,
                 attendance, exams, grades, fees, library, holidays, dress code,
                 scholarships, facilities, or complaints
- memory_only  : answer from conversation history alone
                 (e.g. "what did you just tell me?", "can you repeat that?")
- tool         : use the datetime tool for questions about current date, time,
                 today's day of the week, or the current year

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""

        response = llm.invoke(prompt)
        raw      = response.content.strip().lower()

        if "memory" in raw:
            decision = "memory_only"
        elif "tool" in raw:
            decision = "tool"
        else:
            decision = "retrieve"

        print(f"  [router] route = {decision}")
        return {"route": decision}

    # ── Node 3: Retrieval ─────────────────────────────────
    def retrieval_node(state: CapstoneState) -> dict:
        q_emb   = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)

        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]

        context = "\n\n---\n\n".join(
            f"[{topics[i]}]\n{chunks[i]}"
            for i in range(len(chunks))
        )

        print(f"  [retrieval] sources = {topics}")
        return {"retrieved": context, "sources": topics}

    # ── Node 4: Skip (memory-only path) ───────────────────
    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    # ── Node 5: Tool (datetime) ───────────────────────────
    def tool_node(state: CapstoneState) -> dict:
        try:
            now      = datetime.datetime.now()
            date_str = now.strftime("%A, %d %B %Y")
            time_str = now.strftime("%I:%M %p")
            result   = (
                f"Current date and time: {date_str}, {time_str}. "
                f"Day of week: {now.strftime('%A')}. "
                f"Year: {now.year}."
            )
        except Exception as e:
            result = f"Datetime tool error: {str(e)}"

        print(f"  [tool] {result}")
        return {"tool_result": result}

    # ── Node 6: Generate ──────────────────────────────────
    # Named "generate" because "answer" is reserved in newer LangGraph.
    def generate_node(state: CapstoneState) -> dict:
        question     = state["question"]
        retrieved    = state.get("retrieved", "")
        tool_result  = state.get("tool_result", "")
        messages     = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)

        context_parts = []
        if retrieved:
            context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:
            context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)

        if context:
            system_content = (
                "You are a helpful College FAQ Assistant for students.\n"
                "Answer using ONLY the information provided in the context below.\n"
                "If the answer is not in the context, say clearly: "
                "'I don't have that information in my knowledge base. "
                "Please contact the college administration directly.'\n"
                "Do NOT add information from your own training data.\n"
                "Keep answers clear and concise.\n\n"
                f"{context}"
            )
        else:
            system_content = (
                "You are a helpful College FAQ Assistant.\n"
                "Answer based on the conversation history only.\n"
                "Be concise and friendly."
            )

        if eval_retries > 0:
            system_content += (
                "\n\nIMPORTANT: Your previous answer was flagged for including "
                "information not in the context. This time, use ONLY what is "
                "explicitly stated in the context above."
            )

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            if msg["role"] == "user":
                lc_msgs.append(HumanMessage(content=msg["content"]))
            else:
                lc_msgs.append(AIMessage(content=msg["content"]))
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        print(f"  [generate] {len(response.content)} chars")
        return {"final_answer": response.content}

    # ── Node 7a: Eval ─────────────────────────────────────
    def eval_node(state: CapstoneState) -> dict:
        final_answer = state.get("final_answer", "")
        context      = state.get("retrieved", "")[:500]
        retries      = state.get("eval_retries", 0)

        if not context:
            print("  [eval] skipped (no retrieval context) → 1.0")
            return {"faithfulness": 1.0, "eval_retries": retries + 1}

        prompt = (
            "Rate the faithfulness of this answer against the context.\n"
            "Faithfulness means: does the answer contain ONLY information from the context?\n"
            "Reply with ONLY a number between 0.0 and 1.0.\n"
            "1.0 = fully faithful, 0.5 = some hallucination, 0.0 = mostly hallucinated.\n\n"
            f"Context: {context}\n\n"
            f"Answer: {final_answer[:300]}"
        )

        raw = llm.invoke(prompt).content.strip()
        try:
            score = float(raw.split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 0.5

        gate = "✅ PASS" if score >= FAITHFULNESS_THRESHOLD else "⚠️  RETRY"
        print(f"  [eval] faithfulness = {score:.2f}  {gate}")
        return {"faithfulness": score, "eval_retries": retries + 1}

    # ── Node 7b: Save ─────────────────────────────────────
    def save_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "assistant", "content": state["final_answer"]}]
        return {"messages": msgs}

    return {
        "memory":    memory_node,
        "router":    router_node,
        "retrieve":  retrieval_node,
        "skip":      skip_retrieval_node,
        "tool":      tool_node,
        "generate":  generate_node,
        "eval":      eval_node,
        "save":      save_node,
    }


# ─────────────────────────────────────────────
# Part 4 — Routing Functions
# ─────────────────────────────────────────────

def route_decision(state: CapstoneState) -> str:
    route = state.get("route", "retrieve")
    if route == "tool":
        return "tool"
    if route == "memory_only":
        return "skip"
    return "retrieve"


def eval_decision(state: CapstoneState) -> str:
    score   = state.get("faithfulness", 1.0)
    retries = state.get("eval_retries", 0)
    if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
        return "save"
    return "generate"   # retry — must match node name "generate"


# ─────────────────────────────────────────────
# Part 4 — Graph Assembly
# ─────────────────────────────────────────────

def build_graph(nodes: dict):
    graph = StateGraph(CapstoneState)

    graph.add_node("memory",    nodes["memory"])
    graph.add_node("router",    nodes["router"])
    graph.add_node("retrieve",  nodes["retrieve"])
    graph.add_node("skip",      nodes["skip"])
    graph.add_node("tool",      nodes["tool"])
    graph.add_node("generate",  nodes["generate"])
    graph.add_node("eval",      nodes["eval"])
    graph.add_node("save",      nodes["save"])

    graph.set_entry_point("memory")

    graph.add_edge("memory",    "router")
    graph.add_edge("retrieve",  "generate")
    graph.add_edge("skip",      "generate")
    graph.add_edge("tool",      "generate")
    graph.add_edge("generate",  "eval")
    graph.add_edge("save",      END)

    graph.add_conditional_edges(
        "router",
        route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"}
    )

    graph.add_conditional_edges(
        "eval",
        eval_decision,
        {"generate": "generate", "save": "save"}
    )

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    print("Graph compiled successfully!")
    return app


# ─────────────────────────────────────────────
# Part 5 — Ask helper
# ─────────────────────────────────────────────

def ask(app, question: str, thread_id: str = "default") -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(
        {
            "question":     question,
            "messages":     [],
            "route":        "",
            "retrieved":    "",
            "sources":      [],
            "tool_result":  "",
            "final_answer": "",
            "faithfulness": 0.0,
            "eval_retries": 0,
        },
        config=config
    )
    return result


# ─────────────────────────────────────────────
# Quick smoke test  →  python agent.py
# ─────────────────────────────────────────────

if __name__ == "__main__":
    llm, embedder, collection = load_resources()
    nodes = make_nodes(llm, embedder, collection)
    app   = build_graph(nodes)

    QUICK_TESTS = [
        ("What is the minimum attendance required?",           "test-01"),
        ("What is the fine for returning library books late?", "test-02"),
        ("What is today's date?",                              "test-03"),
        ("What did you just say?",                             "test-03"),
        ("Tell me about pizza recipes",                        "test-04"),
    ]

    for question, tid in QUICK_TESTS:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        result = ask(app, question, thread_id=tid)
        print(f"Route:        {result.get('route')}")
        print(f"Sources:      {result.get('sources')}")
        print(f"Faithfulness: {result.get('faithfulness', 0):.2f}")
        print(f"A: {result.get('final_answer', '')[:300]}")
