import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY: 
    raise ValueError("GROQ_API_KEY is missing from .env")

llm = ChatGroq(model=GROQ_MODEL, temperature=0.1, api_key=GROQ_API_KEY)
def quality_agent(state):
    """
    Combines Fact Search and Web Search Results and generates an organized answer with sources.  
    """
    query = state.get("query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    
    source_ids = state.get("source_ids", [])
    
    # Prepareed information 
    context_blocks = []
    
    for doc in retrieved_docs:
        source_id = doc.get("source_id", "Unknown")
        source_name =  doc.get("source_name", "Unknown source")
        content = doc.get("content", "")
        
        context_blocks.append(
            f"Source ID: {source_id}\n"
            f"Source: {source_name}\n"
            f"Introduction: {content}"
        )
        context = "\n\n".join(context_blocks)
        system_message = SystemMessage (
            content=(
                "You are the BeautySphere AI Qaulity Agent."
                "Your responsibility is to combine, organoze, and imorove skin care information retrieved by"
                "the Fact Search and Web Search Agents. "
                "Use only the provided information. "
                "Do not invent facts, sources, or references. "
                "Provide general skincare information, not medical advice."
            )
        )
        feedback = state.get("feedback", "")
        user_message = HumanMessage(
            content = f""" 
    User Question: {query}
    Retrieved Information: {context}
    Reflective Agent Feedback: {feedback}

    Instructions:
    1. Combine information from birth sources. 
    2. Identify the most relevant information. 
    3. Remove repeated or unncessary details.
    4. Generate a clear and organized answer.
    5. Include supporting source IDs.
    6. Do not invent facts or references. 
    7. Provide general skincare information. not medical advice.
    Generate an accurate and easy to understand answer.
    """
        )
    response = llm.invoke([system_message, user_message])
    answer = (
        response.content
        if isinstance(response.content, str)
        else str(response.content)  
    )
    return {
        "draft_answer": answer.strip()
    }
if __name__ == "__main__":
    test_state = {
        "query": "What ingredients are commonly used for dry skin?",
        
        "retrieved_docs" : [
            {
                "source_code": "RAG_1",
                "source_name": "Internal Knowledge Base",
                "content": "Hyaluronic acid help to attract and retain moisture."
                
            },
            {
                "source_id": "WEB_1",
                "source_name": "External Web Search",
                "content": "Ceramides help to support the skin barrier. "
            }
        ],
        "source_id" : ["RAG_1", "WEB_1"],
        "feedback": ""
    }
    result = quality_agent(test_state)
    print("\n QUALITY AGENT OUTPUT: ")
    print(result["draft_answer"])
