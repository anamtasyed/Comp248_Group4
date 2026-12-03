import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


class WebSearchAgent:
    """
    Web Search Agent (with Web Tool) for COMP 248 Group 4 - Beauty Products Inquiries.
    """

    def __init__(self, max_results: int = 3):
        if not GROQ_API_KEY:
            raise RuntimeError(f"GROQ_API_KEY was not found in {env_path}. Check your .env file.")

        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.1,
            max_retries=2,
            api_key=GROQ_API_KEY,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
        )

        self.max_results = max_results
        self.search_tool = (
            TavilySearchResults(max_results=max_results)
            if TAVILY_API_KEY
            else None
        )

    def optimize_query(self, user_query: str) -> str:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a beauty research web search specialist. Rewrite the user's "
                    "question into a concise, high-precision web search query focusing on "
                    "cosmetic ingredients (INCI), product formulation, safety, or reviews. "
                    "Return ONLY the search query text, nothing else.",
                ),
                ("human", "{query}"),
            ]
        )
        chain = prompt | self.llm
        response = chain.invoke({"query": user_query})
        return response.content.strip()

    def _extract_domain(self, url: str) -> str:
        try:
            return urlparse(url).netloc.replace("www.", "")
        except Exception:
            return "unknown"

    def process_url_content(self, url: str) -> List[str]:
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            if not docs:
                return []
            chunks = self.splitter.split_documents(docs)
            return [chunk.page_content.strip() for chunk in chunks[:3]]
        except Exception as e:
            print(f"[Warning] Could not scrape {url}: {e}")
            return []

    def run(self, task_id: str, user_query: str, deep_scrape: bool = False) -> List[Dict[str, Any]]:
        optimized_query = self.optimize_query(user_query)
        print(f"[Web Search Agent] Optimized Query: {optimized_query}")

        structured_results = []
        timestamp = datetime.now(timezone.utc).isoformat()

        if self.search_tool:
            raw_results = self.search_tool.invoke({"query": optimized_query})
            for idx, item in enumerate(raw_results):
                url = item.get("url", "")
                snippet = item.get("content", "")

                should_scrape = deep_scrape or (len(snippet) < 120 and bool(url))
                extra_chunks = self.process_url_content(url) if should_scrape else []
                combined_text = "\n".join(extra_chunks) if extra_chunks else snippet

                result_hash = hashlib.sha256(f"{task_id}:{url}:{idx}".encode("utf-8")).hexdigest()[:12]

                structured_results.append(
                    {
                        "result_id": f"res_{result_hash}",
                        "task_id": task_id,
                        "agent_name": "WebSearchAgent",
                        "title": item.get("title", f"Beauty Web Result {idx + 1}"),
                        "url": url,
                        "content_snippet": combined_text,
                        "source_domain": self._extract_domain(url),
                        "retrieved_at": timestamp,
                        "relevance_score": item.get("score", 0.85),
                    }
                )
        else:
            print("[Web Search Agent] TAVILY_API_KEY not found. Running fallback WebBaseLoader demo...")
            fallback_url = "https://wikipedia.org"
            chunks = self.process_url_content(fallback_url)
            for idx, chunk_text in enumerate(chunks):
                structured_results.append(
                    {
                        "result_id": f"res_fallback_{idx}",
                        "task_id": task_id,
                        "agent_name": "WebSearchAgent",
                        "title": "Cosmetics Reference Overview",
                        "url": fallback_url,
                        "content_snippet": chunk_text,
                        "source_domain": "en.wikipedia.org",
                        "retrieved_at": timestamp,
                        "relevance_score": 0.80,
                    }
                )

        return structured_results

    def run_from_plan(self, request: Any, plan: Any) -> Dict[str, Any]:
        routes = getattr(plan, "routes", [])
        if "search" not in routes and "web_search" not in routes:
            return {
                "status": "skipped",
                "agent": "WebSearchAgent",
                "results": [],
                "limitations": "Web search route was not requested by the Planner.",
            }

        product_names = getattr(request, "product_names", None) or []
        products_str = f" ({', '.join(product_names)})" if product_names else ""
        enriched_query = f"{request.user_question}{products_str}"

        try:
            results = self.run(
                task_id=request.request_id,
                user_query=enriched_query,
                deep_scrape=False,
            )
            limitations = (
                "No live web results found; verify product name or spelling."
                if not results
                else "Results retrieved from live public web sources; verify medical/clinical claims."
            )
            return {
                "status": "success" if results else "empty",
                "agent": "WebSearchAgent",
                "task_instruction": getattr(plan, "tasks", {}).get("search", ""),
                "results": results,
                "limitations": limitations,
            }
        except Exception as e:
            return {
                "status": "error",
                "agent": "WebSearchAgent",
                "results": [],
                "limitations": f"Web search retrieval failed: {str(e)}",
            }


BeautySearchAgent = WebSearchAgent
