import os
import hashlib
import pymupdf
import time 
from groq import RateLimitError
from pathlib import Path 
from dotenv import load_dotenv
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent
# Load environment variables
DATA_FOLDER = (BASE_DIR / "knowledge-base" / "research-articles")
load_dotenv(BASE_DIR/ ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_Key is missing from .env")
if not GROQ_MODEL_NAME:
    raise ValueError("GROQ_MODEL_NAME is missing from .env")
print("Groq configuration loaded successfully!")

# Locate PDF Fiels
pdf_files = list(DATA_FOLDER.glob("*.pdf"))

if not pdf_files: 
    raise FileNotFoundError("No PDF files found in the data folder.")
print(f"\nFound {len(pdf_files)} PDF files")
# Load PDF documents using PyMuPDf
documents = []
successful_files=0
skipped_files = []

for pdf_file in pdf_files:
    try: 
        # Check for empty files
        doc = pymupdf.open(pdf_file)
        for page_number, page in enumerate(doc, start=1):
          text = page.get_text("text")
          
          if text.strip():
            documents.append(Document(page_content=text, metadata={"source": pdf_file.name, "page": page_number })) 
        doc.close()
        
        successful_files += 1
  
    except Exception as error:
        print(f"Could not load{pdf_file.name}: {error}")
        skipped_files.append(pdf_file.name) 

print("\nPDF loading completed successfully!")
print("Total pages: ", len(documents))

# Display extracted text from the first page 
if documents:
    print("\nExtracted text: ")
    print(documents[0].page_content[:1000])
else:
    raise ValueError("No text extracted from PDF files.")

# STEP 2: Split document into chunks 
if documents: 
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
    chunks = text_splitter.split_documents(documents)
    
    print("\nTotal chunks: ", len(chunks))
    if chunks:
      print("\nText chunking completed successfully! ")
      print("\nFirst chunk")
      print(chunks[0].page_content)
    
    else:
      print("Warning: No documents available for chunking.")
      print("Please check PDF text extraction.")
else:
    print("No documents available. ")

# Step 3: Create Embeddings: 
print("\nCreating HuggingFace embeddings....")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embeddings model loaded successfully!")

# Step 4: Generate unique SHA-256 IDs
chunk_ids = [
    hashlib.sha256(
        (chunk.page_content + str(chunk.metadata)).encode("utf-8")
    ).hexdigest() 
    for chunk in chunks
]
print("Unique chunk IDs guaranted: ", len(chunk_ids))

# Step 5: Create Chroma vector store 
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    ids=chunk_ids,
    collection_name="beautysphere_knowledge",
    persist_directory=str(BASE_DIR /"chromadb")
)
print("\nVector store ready for retrieval ")

# Part 6: Create Retriever: 
print("\n Creating Retriever...")
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k" : 3}
)
print("Retriever created successfully!")
# Part 7: 
print("\nInitializing Groq LLM...")
llm = ChatGroq(
    model=GROQ_MODEL_NAME,
    temperature=0,
    api_key=GROQ_API_KEY
)
print("Groq LLM initialized successfully! ")

# Step 8: 
prompt = ChatPromptTemplate.from_messages([
    ("system", """ 
     You are really helpful AI assistant,
     Answer the question using only provided context,
     if the answer id not available in the context,
     simply mention that you dont know.
    
    Context: {context}
    """),
    ("human", "{input}")
])
print("Prompt template created successfully! ")

# Step 9: 
document_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, document_chain)

print("RAG retrieval chain created successfully! ")

# Step 10:
print("\n Testing RAG question answering")

question = "What are the performance requirements of the system? "
response = rag_chain.invoke({
    "input": question
})
print("\nQuestion:", question)
print("\nBot Answer: ")

print(response["answer"])

print("\nSource Documents: ")

for i, doc in enumerate(response["context"], start=1):
    print(f"\nSource{i}:")
    print("File:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
    print(doc.page_content[:300])
    
print("\nRAG pipeline executed successfully!!")
# Testing queries
questions = [
    # 1. Skincare Ingredients
    "Which ingredient really good for dark circles and spots?",
    "What do you recommend for fine lines and wrinkles?",
    "Do you know about kids skin care routines specially in winters ",
    "Which product is the best for skin redness?",
    "What ingredients are recommened for acne-prone skin?",
    "What are the benefits of niacinamide?",
    "What ingredients help with dry skin?",
    "What are the potential risks of cosmetic products?", 
    "Can fragrance cause skin irritation?",
    
    # 2. Cosmetic Product Inquiry
    "What are the potential health risks of cosmetic products?",
    "What are the benefote of parabens?",
    "Why should consumers be aware if chemicals in cosmetics?",
    "Are there any potential risks for enlarged pores?",
    "Which ingredients are the best for extreme dry skin?,"
    
    # 3. Sunscreen and protection
    "Why is sunscreen important to apply in winters as well?",
    "What should consumers consider when selecting skincare products?",
    "How can personal care products contribute to chemical exposure?",
    
    # 4. Research and Dermatology
    "What skincare ingredients do drematologists recommend?",
    "What is a Delphi ceonsensus study?",
    "What are the differences between ingredients recommend for dry and oily skin?",
    "What are the topical ingredients used in skincare?",
    
    # 5. Advaced RAG Testi
    "How can some fragrances cause Thyroid?",
    "What are the potential effects of cosmetic chemicals on human health?",
    "Which research documents discuss personal care product safety?"
]
# RAG Evaluation
successful_answers = 0
unanswered_questions = 0
failed_requests = 0
total_questions = len(questions)

insufficient_phrases = [
    "Dont have sufficient information",
    "Do not have sufficient information",
    "It is not included in the context",
    "It is not available in the context",
    "Can not find the answer",
    "unable to answer"
] 
for i, question in enumerate(questions, start=1):
    print("\n" + "=" * 70)
    print(f"QUESTION {i}: {question}")
    print("=" * 70)
    
    try:
       response = rag_chain.invoke({"input": question})
       answer = response["answer"]    

       print("\nBeautySphere Answer")
       print(answer)
    
       print("\nSource Documents: ")
    
       for doc in response["context"]:
        print("\nSource:", doc.metadata.get("source"))
        print("Page:", doc.metadata.get("page"))
        
     # Check whether the system ahs sufficient information

       if any(phrase in answer.lower() for phrase in insufficient_phrases):
          unanswered_questions += 1
          print("\nStatus: INSUFFICIENT INFORMATION")
       else:
         successful_answers += 1
         print("\nStatus: ANSWER GENERATED")
         time.sleep(5)
         
    except RateLimitError:
        failed_requests += 1
        print("\n Status: API RATE LIMIT - QUESTION NOT EVALUATED")
        time.sleep(10)
        
    except Exception as error:
        failed_requests += 1
        
        print("\n Status: REQUEST FAILED")
        print("Error: ", error)
        
    # Final Rag Evaluation Summary
evaluated_questions = successful_answers + unanswered_questions
success_rate = (
    successful_answers / total_questions * 100
    if total_questions else 0
)
unanswered_rate = (
    unanswered_questions / total_questions * 100
    if total_questions else 0
)
print("\n" + "=" * 65)
print("BEAUTYSPGHERE AI - RAG EVALUATION")
print("=" * 65)

print(f"Total Questions Tested: {total_questions}")
print(f"Questions Evaluated: {evaluated_questions}")
print("-" * 65)

print(f"Successfully Answered: {successful_answers}")
print(f"Insufficient Information: {unanswered_questions}")
print(f"Failed API Requests: {failed_requests}")

print(f"Answer Generation Rate: {success_rate:.2f}%")
print(f"Unanswered Question Rate: {unanswered_rate:.2f}&")
print("-" * 65)

print("\nQueries completed, Thanks for using BeautySphere AI !")
