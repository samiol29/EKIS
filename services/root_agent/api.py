# services/root_agent/api.py

import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from services.root_agent.root_agent import RootAgent
from services.root_agent.schemas import AgentResponse
from services.root_agent.subagents.document_agent import DocumentAgent
from services.retrieval.pipeline import get_service

UPLOAD_DIR = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="EKIS Root Agent API")

root_agent = RootAgent()
doc_agent = DocumentAgent()


@app.on_event("startup")
def check_index():
    get_service().load()  # refuse to start if the index and documents differ

class QueryRequest(BaseModel):
    user_id: str
    session_id: str
    text: str
    entities: dict | None = None

@app.post("/query", response_model=AgentResponse)
def query(req: QueryRequest):
    return root_agent.handle(req)

@app.post("/upload_file")
async def upload_file(file: UploadFile = File(...), 
                      user_id: str = "u1", 
                      session_id: str = "s1"):

    # Only the final name, so an uploaded filename cannot write outside uploads/.
    filename = os.path.basename(file.filename)
    dst_path = os.path.join(UPLOAD_DIR, filename)

    # Save file
    try:
        content = await file.read()
        with open(dst_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Ingest document
    entities = {"filepath": dst_path, "filename": filename}
    result = doc_agent.ingest_document(entities)

    return {"status": "ok", "filepath": dst_path, "ingest_result": result}

# -------------------------
# INDEX STATUS ENDPOINT
# -------------------------
@app.get("/index_status")
def index_status():
    status = get_service().status()
    return {
        "faiss_vectors": status["vectors"],
        "id_map_length": status["chunks"],
        "document_count": status["documents"]
    }

@app.get("/health")
def health():
    return {"status": "ok"}
