from langchain.chains import RetrievalQA
from typing import List, Dict, Any
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate


# Simple conversation memory store (in-memory) -- replace with Redis/DB for production
CONVERSATION_HISTORY: Dict[str, List[Dict[str, str]]] = {}


# ✅ Use a valid, supported model
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

def get_groq_llm(streaming: bool = False):
    """Return a configured Groq chat model usable with LangChain."""
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.3,
        streaming=streaming
    )
    return llm
def summarize_document_with_limit(text, chunk_size=3000):
    """Split long text into smaller chunks and summarize sequentially."""
    from textwrap import wrap
    summaries = []
    for chunk in wrap(text, chunk_size):
        try:
            response = llm.invoke(f"Summarize this text briefly:\n{chunk}")
            summaries.append(response.content)
        except Exception as e:
            print(f"⚠️ Error summarizing chunk: {e}")
    return " ".join(summaries)

def summarize_document(vectordb, top_k: int = 6) -> str:
    """Produce a single consolidated summary for the document using retrieval + Groq LLM."""
    llm = get_groq_llm()
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectordb.as_retriever(search_kwargs={"k": top_k}))
    
    prompt = """
    You are an expert research assistant. Read retrieved document chunks and create a concise, structured summary.
    Include: (1) One-line TL;DR, (2) Key contributions/findings, (3) Methodology / approach, (4) Notable results/metrics, (5) Limitations & future work, (6) Short list of 3 follow-up questions a researcher might ask.
    """
    
    # Use the chain to answer a single high-level summarization prompt
    result = qa.run(prompt)
    return result


def answer_question(vectordb, question: str, user_id: str = "default", top_k: int = 6) -> str:
    """Answer follow-up user questions using the vectorstore + Groq model and maintain simple memory."""
    # track conversation
    if user_id not in CONVERSATION_HISTORY:
        CONVERSATION_HISTORY[user_id] = []
    
    CONVERSATION_HISTORY[user_id].append({"role": "user", "content": question})
    
    llm = get_groq_llm()
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="map_reduce", retriever=vectordb.as_retriever(search_kwargs={"k": top_k}))
    
    answer = qa.run(question)
    
    CONVERSATION_HISTORY[user_id].append({"role": "assistant", "content": answer})
    return answer


def get_conversation(user_id: str = "default") -> List[Dict[str, str]]:
    return CONVERSATION_HISTORY.get(user_id, [])



