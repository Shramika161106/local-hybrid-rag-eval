from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag import RagPipeline

app = FastAPI(title="Local Hybrid RAG API", version="0.1.0")
rag = RagPipeline(source_filter="CSE(AIML)_NEP_SEM V-VI.pdf")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "backend": rag.llm.backend,
        "llm_status": rag.llm.status_reason,
        "indexed_chunks": len(rag.retriever.chunks),
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    try:
        return rag.answer(query=req.query, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

from fastapi.staticfiles import StaticFiles

app.mount("/", StaticFiles(directory="ui", html=True), name="ui")