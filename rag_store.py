import os
from typing import Any
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

PERSIST_DIR = "./chroma_beauty_db"
COLLECTION_NAME = "beauty_products_rag"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SEED_DOCS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "doc_niacinamide_01",
        "Niacinamide (vitamin B3) is commonly used in skincare formulations at 2% to 5% "
        "to support skin barrier function, reduce the appearance of uneven tone, and help "
        "regulate sebum production. Mild irritation or redness can occur at higher concentrations.",
        {"doc_id": "doc_niacinamide_01", "source_name": "PubMed Cosmetic Review", "page": 1},
    ),
    (
        "doc_ceramides_02",
        "Ceramides, cholesterol, and free fatty acids are lipid components that help maintain "
        "the stratum corneum barrier and reduce transepidermal water loss in dry or compromised skin.",
        {"doc_id": "doc_ceramides_02", "source_name": "Dermatology Formulation Notes", "page": 3},
    ),
    (
        "doc_sensitive_03",
        "Fragrance-free products with soothing ingredients like colloidal oatmeal or panthenol "
        "are often preferred for sensitive skin. Performing a small patch test before full use "
        "helps check individual tolerance. Cosmetics cannot cure medical skin diseases.",
        {"doc_id": "doc_sensitive_03", "source_name": "Health Canada Cosmetic Guidance", "page": 2},
    ),
]


def get_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    existing = store.get(limit=1)
    if not existing or not existing.get("ids"):
        docs = [
            Document(page_content=text, metadata=meta)
            for doc_id, text, meta in SEED_DOCS
        ]
        ids = [doc_id for doc_id, _, _ in SEED_DOCS]
        store.add_documents(documents=docs, ids=ids)
    return store


def retrieve_beauty_docs(query: str, k: int = 3) -> list[dict[str, Any]]:
    store = get_vectorstore()
    results = store.similarity_search(query, k=k)
    formatted: list[dict[str, Any]] = []

    for idx, doc in enumerate(results):
        meta = doc.metadata or {}
        source_id = meta.get("doc_id") or f"chunk_{idx + 1}"
        formatted.append(
            {
                "source_id": source_id,
                "source_name": meta.get("source_name", "Beauty Knowledge Base"),
                "page": meta.get("page", "N/A"),
                "content": doc.page_content,
            }
        )

    return formatted
