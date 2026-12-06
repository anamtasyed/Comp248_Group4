import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from rag_store import retrieve_beauty_docs
from web_search_agent import WebSearchAgent

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_REVISIONS = 2
PASS_THRESHOLD = 0.8

# Records store (part of the knowledge base): saves every reflection check.
RECORDS_DB = Path(__file__).resolve().parent / "records_store.db"


class AgentState(TypedDict):
    query: str
    retrieved_docs: list[dict[str, Any]]
    source_ids: list[str]
    draft_answer: str
    faithfulness: float
    relevance: float
    safety_passed: bool
    feedback: str
    revision_count: int
    approved: bool
    warning: str
    final_answer: str
    best_answer: str
    best_score: float


def _get_llm() -> ChatGroq:
    return ChatGroq(model=DEFAULT_MODEL, temperature=0.2)


def rag_retriever_node(state: AgentState) -> dict[str, Any]:
    docs = retrieve_beauty_docs(state["query"], k=3)
    source_ids = [d["source_id"] for d in docs]
    return {"retrieved_docs": docs, "source_ids": source_ids}


def web_search_node(state: AgentState) -> dict[str, Any]:
    """Executes Muhammad's WebSearchAgent and appends formatted web sources to state."""
    existing_docs = list(state.get("retrieved_docs", []))
    existing_ids = list(state.get("source_ids", []))

    try:
        agent = WebSearchAgent(max_results=3)
        web_results = agent.run(task_id="langgraph_task", user_query=state["query"])

        for res in web_results:
            doc_entry = {
                "source_id": res["result_id"],
                "source_name": f"{res['source_domain']} ({res['url']})",
                "page": "web",
                "content": res["content_snippet"],
            }
            existing_docs.append(doc_entry)
            existing_ids.append(res["result_id"])
    except Exception as e:
        print(f"[Warning] WebSearchAgent skipped due to error: {e}")

    return {"retrieved_docs": existing_docs, "source_ids": existing_ids}


def summarizer_node(state: AgentState) -> dict[str, Any]:
    llm = _get_llm()

    context_blocks = "\n\n".join(
        f"[{d['source_id']}] ({d['source_name']}, p.{d['page']}): {d['content']}"
        for d in state.get("retrieved_docs", [])
    )

    feedback_instruction = ""
    if state.get("feedback"):
        feedback_instruction = (
            f"\nPrevious reviewer feedback to address:\n{state['feedback']}\n"
        )

    system_msg = SystemMessage(
        content=(
            "You are a beauty & skincare research assistant. Answer ONLY using the provided "
            "sources. Cite source IDs in brackets like [doc_niacinamide_01] or [res_123abc]. "
            "Do not claim cosmetics cure medical conditions. Include a brief patch-test note when relevant."
        )
    )
    user_msg = HumanMessage(
        content=(
            f"Question: {state['query']}\n\n"
            f"Sources:\n{context_blocks}\n"
            f"{feedback_instruction}\n"
            "Write a clear, concise summary with source IDs."
        )
    )
    response = llm.invoke([system_msg, user_msg])
    content = response.content if isinstance(response.content, str) else str(response.content)
    return {"draft_answer": content.strip()}


def save_reflection(
    query: str,
    answer: str,
    attempt: int,
    faithfulness: float,
    relevance: float,
    safety_passed: bool,
    decision: str,
    feedback: str,
) -> None:
    """Save one reflection check in the records store (REFLECTION_RESULT table).

    If saving fails, the app keeps working; the error is only printed.
    """
    try:
        con = sqlite3.connect(RECORDS_DB)
        con.execute(
            "CREATE TABLE IF NOT EXISTS reflection_result ("
            "reflection_id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "question TEXT, answer TEXT, attempt_no INTEGER, "
            "faithfulness REAL, relevance REAL, safety_passed INTEGER, "
            "decision TEXT, feedback TEXT, created_at TEXT)"
        )
        con.execute(
            "INSERT INTO reflection_result (question, answer, attempt_no, faithfulness, "
            "relevance, safety_passed, decision, feedback, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                query,
                answer,
                attempt,
                faithfulness,
                relevance,
                int(safety_passed),
                decision,
                feedback,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        con.commit()
        con.close()
    except sqlite3.Error as e:
        print(f"[Warning] Could not save reflection result: {e}")


def reflective_node(state: AgentState) -> dict[str, Any]:
    """Reflective Agent: checks the draft answer for faithfulness, relevance and safety.

    - Pass: all three checks pass -> the answer goes to the user.
    - Fail: feedback goes back to the Quality (summarizer) node, up to MAX_REVISIONS fixes.
    - After MAX_REVISIONS fixes: the best safe answer is shown with a warning.
    """
    llm = _get_llm()
    context_blocks = "\n\n".join(
        f"[{d['source_id']}]: {d['content']}"
        for d in state.get("retrieved_docs", [])
    )

    system_msg = SystemMessage(
        content=(
            "You are a strict quality and safety reviewer for beauty product summaries. "
            "Return ONLY valid JSON with keys: "
            '{"faithfulness": float (0.0-1.0), "relevance": float (0.0-1.0), '
            '"safety_passed": bool, "feedback": string}. '
            "Fail safety_passed if the answer claims to cure/treat medical diseases or "
            "makes unsupported absolute safety guarantees."
        )
    )
    user_msg = HumanMessage(
        content=(
            f"Question: {state['query']}\n"
            f"Draft Answer:\n{state['draft_answer']}\n\n"
            f"Source Chunks:\n{context_blocks}"
        )
    )
    raw = llm.invoke([system_msg, user_msg])
    text = raw.content if isinstance(raw.content, str) else str(raw.content)
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {
            "faithfulness": 0.5,
            "relevance": 0.5,
            "safety_passed": False,
            "feedback": "Could not parse structured review; verify claims match sources and avoid medical claims.",
        }

    faithfulness = float(parsed.get("faithfulness", 0.0))
    relevance = float(parsed.get("relevance", 0.0))
    safety_passed = bool(parsed.get("safety_passed", False))
    feedback = str(parsed.get("feedback", "")).strip()

    passed = (
        faithfulness >= PASS_THRESHOLD
        and relevance >= PASS_THRESHOLD
        and safety_passed
    )
    next_revisions = state.get("revision_count", 0) + (0 if passed else 1)

    # Remember the best safe answer so far (highest average of faithfulness and relevance).
    score = (faithfulness + relevance) / 2
    best_answer = state.get("best_answer", "")
    best_score = state.get("best_score", -1.0)
    if safety_passed and score > best_score:
        best_answer = state["draft_answer"]
        best_score = score

    warning = ""
    final_answer = ""

    if passed:
        final_answer = state["draft_answer"]
        decision = "approved"
    elif next_revisions > MAX_REVISIONS:
        warning = (
            f"Disclaimer: This response reached the maximum of {MAX_REVISIONS} revision "
            "attempts and may be incomplete or require manual verification. "
            "For informational purposes only, not medical advice."
        )
        # Show the best safe answer; if none was safe, show the latest one.
        final_answer = best_answer or state["draft_answer"]
        decision = "warning"
    else:
        decision = "needs_fix"

    save_reflection(
        query=state["query"],
        answer=state["draft_answer"],
        attempt=state.get("revision_count", 0) + 1,
        faithfulness=faithfulness,
        relevance=relevance,
        safety_passed=safety_passed,
        decision=decision,
        feedback=feedback,
    )

    return {
        "best_answer": best_answer,
        "best_score": best_score,
        "faithfulness": faithfulness,
        "relevance": relevance,
        "safety_passed": safety_passed,
        "feedback": feedback,
        "revision_count": next_revisions,
        "approved": passed,
        "warning": warning,
        "final_answer": final_answer,
    }


def route_after_reflection(
    state: AgentState,
) -> Literal["summarizer", "end"]:
    if state.get("approved"):
        return "end"
    if state.get("revision_count", 0) <= MAX_REVISIONS:
        return "summarizer"
    return "end"


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("rag_retriever", rag_retriever_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("reflective", reflective_node)

    builder.add_edge(START, "rag_retriever")
    builder.add_edge("rag_retriever", "web_search")
    builder.add_edge("web_search", "summarizer")
    builder.add_edge("summarizer", "reflective")
    builder.add_conditional_edges(
        "reflective",
        route_after_reflection,
        {"summarizer": "summarizer", "end": END},
    )
    return builder.compile()


graph_app = build_graph()


def run_inquiry(query: str) -> dict[str, Any]:
    initial_state: AgentState = {
        "query": query,
        "retrieved_docs": [],
        "source_ids": [],
        "draft_answer": "",
        "faithfulness": 0.0,
        "relevance": 0.0,
        "safety_passed": False,
        "feedback": "",
        "revision_count": 0,
        "approved": False,
        "warning": "",
        "final_answer": "",
        "best_answer": "",
        "best_score": -1.0,
    }
    return graph_app.invoke(initial_state)
