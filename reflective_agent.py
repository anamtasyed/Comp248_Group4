"""Reflective Agent for BeautySphere AI.

Checks each draft answer for faithfulness, relevance and safety.
If the answer fails, feedback is sent back to the Quality (summarizer) node,
up to MAX_REVISIONS fixes. Every check is saved in the records store (SQLite).
"""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_REVISIONS = 2
PASS_THRESHOLD = 0.8

# Records store (part of the knowledge base): saves every reflection check.
RECORDS_DB = Path(__file__).resolve().parent / "records_store.db"


def _get_llm() -> ChatGroq:
    return ChatGroq(model=DEFAULT_MODEL, temperature=0.2)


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


def reflective_node(state: dict[str, Any]) -> dict[str, Any]:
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
    state: dict[str, Any],
) -> Literal["summarizer", "end"]:
    if state.get("approved"):
        return "end"
    if state.get("revision_count", 0) <= MAX_REVISIONS:
        return "summarizer"
    return "end"
