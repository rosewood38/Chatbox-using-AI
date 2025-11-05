# from langchain_community.document_loaders import PyPDFLoader   # ✅ Correct
# from langchain.text_splitter import RecursiveCharacterTextSplitter  # ✅ Correct for v0.2+
# from langchain_community.vectorstores import FAISS   # ✅ Correct
# from langchain_community.embeddings import HuggingFaceEmbeddings  # ✅ Correct
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS



# Assuming line 15 has a function definition like this:
def load_pdf(pdf_path):
    """Load PDF and return list of LangChain Documents"""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents

def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    docs = text_splitter.split_documents(documents)
    return docs

def build_vectorstore(documents, persist_path=None):
    """Build vector store from documents"""
    embeddings = HuggingFaceEmbeddings()
    
    if persist_path and os.path.exists(persist_path):
        vectorstore = FAISS.load_local(persist_path, embeddings)
        vectorstore.add_documents(documents)
    else:
        vectorstore = FAISS.from_documents(documents, embeddings)
    
    if persist_path:
        vectorstore.save_local(persist_path)
    
    return vectorstore