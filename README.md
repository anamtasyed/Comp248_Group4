# BeautySphere AI

COMP 248 - AI System Design - Group 4

This app answers questions about beauty products and skincare.
It finds information, writes a short answer with sources, and checks the answer before showing it.

Note: This is not medical advice.


## How it works

1. Fact Search looks in our saved documents (ChromaDB).
2. Web Search looks online (Tavily).
3. Quality Agent writes a short answer with sources.
4. Reflective Agent checks the answer:
   - Is it true? (faithfulness score 0.8 or more)
   - Is it on topic? (relevance score 0.8 or more)
   - Is it safe? (no medical claims)

If the answer fails, it is fixed up to 2 times.
The scores are saved in records_store.db.


## Files

- app.py: the app screen (Streamlit)
- graph_app.py: connects all the steps (LangGraph)
- rag_store.py: Fact Search (ChromaDB)
- web_search_agent.py: Web Search (Tavily)
- quality_agent.py: Quality Agent
- factsearch.py: builds the knowledge base from the PDFs

## Requirements

- Python 3.12
- A free Groq API key (console.groq.com)
- A free Tavily API key (tavily.com), optional

Main libraries (all versions are in requirements.txt):

- LangChain 1.5.2
- LangGraph 1.2.22
- Groq (langchain-groq 1.2.1), model: openai/gpt-oss-20b
- ChromaDB 1.5.9
- Sentence Transformers 6.3.0 (all-MiniLM-L6-v2)
- Streamlit 1.67.0
- SQLite (built into Python)


## Setup

Step 1. Download the code

    git clone https://github.com/anamtasyed/Comp248_Group4.git
    cd Comp248_Group4

Step 2. Make a virtual environment

    python -m venv .venv
    .venv\Scripts\activate

Step 3. Install the libraries

    pip install -r requirements.txt

Step 4. Add your keys

Make a file called .env in the project folder and write:

    GROQ_API_KEY=your_groq_key
    TAVILY_API_KEY=your_tavily_key

You can get free keys from console.groq.com and tavily.com


## Run

    streamlit run app.py

Then open http://localhost:8501 in your browser.
Ask a question and click "Reflection & Sources" to see the scores.


## Common problems

- "GROQ_API_KEY is missing": make sure the .env file is in the same folder as app.py.
- "ModuleNotFoundError": run .venv\Scripts\activate again.
- "SSL certificate" error: run pip install truststore, then add these 2 lines at the top of app.py on your computer only:

    import truststore
    truststore.inject_into_ssl()

