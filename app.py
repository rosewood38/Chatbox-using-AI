# from fastapi import FastAPI, UploadFile, File, HTTPException   # ✅ Correct
# from pathlib import Path  # ✅ Correct
# import shutil, uuid  # ✅ Correct
# from retriever import load_pdf, split_documents, build_vectorstore  # ✅ Correct
# from summarizer import summarize_document, answer_question, get_conversation  # ✅ Correct
# from dotenv import load_dotenv   # ✅ Correct
# from langchain_community.vectorstores import FAISS  # ✅ Correct
import traceback
from fastapi.responses import JSONResponse
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil, uuid, os, sys
from retriever import load_pdf, split_documents, build_vectorstore
from summarizer import summarize_document, answer_question, get_conversation
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from pydantic import BaseModel
from fastapi import HTTPException

load_dotenv()
os.environ["PYTHONUNBUFFERED"] = "1"
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)
PERSIST = Path("vectorstores")
PERSIST.mkdir(exist_ok=True)

app = FastAPI(title="LLM Research Assistant")
@app.middleware("http")
async def catch_exceptions_middleware(request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        tb = traceback.format_exc()
        print("\n🔥🔥🔥 UNCAUGHT ERROR 🔥🔥🔥")
        print(tb)
        print("🔥🔥🔥 END OF TRACEBACK 🔥🔥🔥\n")
        sys.stdout.flush()
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "traceback": tb},
        )
DOC_REGISTRY = {}

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    file_name = file.filename.replace(" ", "_")
    dest = UPLOADS_DIR / file_name
    with open(dest, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # load & index
    raw_docs = load_pdf(str(dest))
    split_docs = split_documents(raw_docs)
    
    uid = str(uuid.uuid4())
    persist_path = str(PERSIST / uid)
    vectordb = build_vectorstore(split_docs, persist_path=persist_path)
    
    DOC_REGISTRY[uid] = persist_path
    print("✅ File saved", flush=True)
    return {"doc_id": uid, "message": "uploaded and indexed"}


@app.post("/summarize/{doc_id}")
async def summarize(doc_id: str):
    print(f"🟢 Received summarize request for doc_id: {doc_id}")
    sys.stdout.flush()

    if doc_id not in DOC_REGISTRY:
        print("❌ Document not found in registry")
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        vectordb_path = DOC_REGISTRY[doc_id]
        print(f"📂 Loading FAISS DB from: {vectordb_path}")
        sys.stdout.flush()

        # vectordb = FAISS.load_local(vectordb_path, HuggingFaceEmbeddings())
        vectordb = FAISS.load_local(vectordb_path, HuggingFaceEmbeddings(), allow_dangerous_deserialization=True)

        print("✅ FAISS DB loaded successfully")
        sys.stdout.flush()

        summary = summarize_document(vectordb)
        print("✅ Summarization complete")
        sys.stdout.flush()

        return {"doc_id": doc_id, "summary": summary}

    except Exception as e:
        tb = traceback.format_exc()
        print("\n🔥🔥🔥 ERROR DURING SUMMARIZATION 🔥🔥🔥")
        print(tb)
        print("🔥🔥🔥 END 🔥🔥🔥\n")
        sys.stdout.flush()
        return JSONResponse(status_code=500, content={"error": str(e), "traceback": tb})
   


class QuestionRequest(BaseModel):
    question: str
    user_id: str = "default"

@app.post("/ask/{doc_id}")
def ask(doc_id: str, payload: dict):
    question = payload.get("question")
    user_id = payload.get("user_id", "default")
    if not question:
        raise HTTPException(status_code=400, detail="Please provide a 'question' in JSON body")
    
    if doc_id not in DOC_REGISTRY:
        return {"status": "ok"}
    
    vectordb = FAISS.load_local(DOC_REGISTRY[doc_id], HuggingFaceEmbeddings(), allow_dangerous_deserialization=True)
#     vectordb = FAISS.load_local(
#     vectordb_path,
#     HuggingFaceEmbeddings(),
#     allow_dangerous_deserialization=True
# )

    
    answer = answer_question(vectordb, question)
    return {"doc_id": doc_id, "answer": answer}




