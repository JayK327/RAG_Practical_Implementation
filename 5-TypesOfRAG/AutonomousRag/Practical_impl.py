# -------------------------
# Full End-to-End Autonomous RAG
# -------------------------

import os
from typing import List
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader, ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.graph import StateGraph, END

# -------------------------
# Environment & LLM
# -------------------------
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = init_chat_model("groq:llama-3.3-70b-versatile")

# -------------------------
# Embeddings + Vectorstore for internal docs
# -------------------------
from langchain_huggingface import HuggingFaceEmbeddings
model_name = "sentence-transformers/all-MiniLM-L6-v2"
embedding = HuggingFaceEmbeddings(model_name=model_name)

docs = TextLoader("research_notes.txt", encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
vectorstore = FAISS.from_documents(chunks, embedding=embedding)
text_retriever = vectorstore.as_retriever()

# -------------------------
# Wikipedia tool
# -------------------------
wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

# -------------------------
# Agent State
# -------------------------
class AutonomousRAGState(BaseModel):
    question: str
    refined_question: str = ""
    retrieved_text_docs: List[Document] = []
    retrieved_yt_docs: List[Document] = []
    retrieved_wiki: str = ""
    retrieved_arxiv: str = ""
    final_answer: str = ""
    reflection: str = ""
    attempts: int = 0
    verified: bool = False

# -------------------------
# Retrieval Nodes
# -------------------------
def retrieve_text(state: AutonomousRAGState) -> AutonomousRAGState:
    docs = text_retriever.invoke(state.refined_question or state.question)
    print("[Text Retriever] Docs:", len(docs))
    return state.model_copy(update={"retrieved_text_docs": docs})

def retrieve_youtube(state: AutonomousRAGState) -> AutonomousRAGState:
    content = """
    This video explains how agentic AI systems rely on feedback loops, memory, and tool use.
    Temporal reasoning and autonomous tasking are emphasized.
    """
    doc = Document(page_content=content, metadata={"source": "youtube"})
    print("[YouTube Retriever] Content snippet:", content[:100])
    return state.model_copy(update={"retrieved_yt_docs": [doc]})

def retrieve_wiki(state: AutonomousRAGState) -> AutonomousRAGState:
    query = state.refined_question or state.question
    result = wiki_tool.invoke(query)
    snippet = result[:500] if result else "No Wikipedia info."
    print("[Wikipedia Retriever] Snippet:", snippet[:100])
    return state.model_copy(update={"retrieved_wiki": snippet})

def retrieve_arxiv(state: AutonomousRAGState) -> AutonomousRAGState:
    try:
        loader = ArxivLoader(state.refined_question or state.question)
        results = loader.load()
        text = "\n\n".join(doc.page_content for doc in results[:2])
    except Exception:
        text = "No ArXiv info."
    snippet = text[:500]
    print("[ArXiv Retriever] Snippet:", snippet[:100])
    return state.model_copy(update={"retrieved_arxiv": snippet})

# -------------------------
# Answer synthesis node
# -------------------------
def synthesize_answer(state: AutonomousRAGState) -> AutonomousRAGState:
    context = ""
    context += "\n\n[Text Docs]\n" + "\n".join([doc.page_content for doc in state.retrieved_text_docs])
    context += "\n\n[YouTube Transcript]\n" + "\n".join([doc.page_content for doc in state.retrieved_yt_docs])
    context += "\n\n[Wikipedia]\n" + state.retrieved_wiki
    context += "\n\n[ArXiv]\n" + state.retrieved_arxiv

    prompt = f"""
You are an expert AI assistant. Using the retrieved context below, answer the question completely.

Question: {state.question}

Context:
{context}

Final Answer:
"""
    answer = llm.invoke(prompt).content.strip()
    return state.model_copy(update={"final_answer": answer})

# -------------------------
# Self-reflection node
# -------------------------
def self_reflect(state: AutonomousRAGState) -> AutonomousRAGState:
    prompt = f"""
Reflect on the answer below. Is it complete, accurate, and coherent?

Question: {state.question}
Answer: {state.final_answer}

Respond 'YES' if complete, else 'NO' and explain.
"""
    result = llm.invoke(prompt).content.strip()
    verified = "yes" in result.lower()
    return state.model_copy(update={"reflection": result, "verified": verified})

# -------------------------
# Build Graph
# -------------------------
builder = StateGraph(AutonomousRAGState)

builder.add_node("retrieve_text", retrieve_text)
builder.add_node("retrieve_youtube", retrieve_youtube)
builder.add_node("retrieve_wiki", retrieve_wiki)
builder.add_node("retrieve_arxiv", retrieve_arxiv)
builder.add_node("synthesize", synthesize_answer)
builder.add_node("reflect", self_reflect)

builder.set_entry_point("retrieve_text")
builder.add_edge("retrieve_text", "retrieve_youtube")
builder.add_edge("retrieve_youtube", "retrieve_wiki")
builder.add_edge("retrieve_wiki", "retrieve_arxiv")
builder.add_edge("retrieve_arxiv", "synthesize")
builder.add_edge("synthesize", "reflect")
builder.add_edge("reflect", END)

graph = builder.compile()

# -------------------------
# Run the Autonomous RAG Agent
# -------------------------
if __name__ == "__main__":
    query = "Explain transformer agents, agentic AI loops, and their latest research evolution."
    init_state = AutonomousRAGState(question=query)
    final_state = graph.invoke(init_state)

    # -------------------------
    # Print each tool's output
    # -------------------------
    print("\n--- Text Docs ---")
    for doc in final_state["retrieved_text_docs"]:
        print("-", doc.page_content[:200], "...")

    print("\n--- YouTube Transcript ---")
    for doc in final_state["retrieved_yt_docs"]:
        print("-", doc.page_content[:200], "...")

    print("\n--- Wikipedia ---\n", final_state["retrieved_wiki"][:500], "...")
    print("\n--- ArXiv ---\n", final_state["retrieved_arxiv"][:500], "...")
    print("\n--- Final Answer ---\n", final_state["final_answer"])
    print("\n--- Reflection ---\n", final_state["reflection"])
    print("Verified:", final_state["verified"])
    print("Attempts:", final_state["attempts"])