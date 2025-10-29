from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from rag_service import RAGService

app = FastAPI(title="Data-to-Insight RAG API", version="1.0.0")
rag_service = RAGService()

class QueryRequest(BaseModel):
    q: str
    top_k: Optional[int] = 5

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "RAG API"}

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        result = rag_service.process_query(request.q, request.top_k)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.post("/refresh-embeddings")
async def refresh_embeddings():
    try:
        rag_service.generate_embeddings()
        return {"status": "success", "message": "Embeddings refreshed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error refreshing embeddings: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
