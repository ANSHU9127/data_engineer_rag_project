import duckdb
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import ollama
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self):
        self.vector_db = QdrantClient(host="qdrant", port=6333)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.collection_name = "nyc_taxi_embeddings"
        self.setup_vector_collection()
        self.setup_duckdb()

    def setup_vector_collection(self):
        try:
            self.vector_db.get_collection(self.collection_name)
            logger.info("Collection already exists")
        except Exception:
            self.vector_db.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )
            logger.info("Created new collection")

    def setup_duckdb(self):
        self.conn = duckdb.connect()
        self.conn.execute("""INSTALL delta; LOAD delta;""")

    def generate_embeddings(self):
        sample_data = [
            {
                "id": 1,
                "text": "Trip with 2 passengers, distance 3.5 miles, fare $15.50, duration 12 minutes",
                "metadata": {"table": "gold.trip_summaries", "row_id": 1}
            },
            {
                "id": 2,
                "text": "Long trip with 1 passenger, distance 18.2 miles, fare $45.75, duration 35 minutes",
                "metadata": {"table": "gold.trip_summaries", "row_id": 2}
            },
            {
                "id": 3,
                "text": "Average daily fare: $25.30, total trips: 1250, avg distance: 4.2 miles",
                "metadata": {"table": "gold.daily_kpis", "row_id": 1}
            }
        ]

        points = []
        for item in sample_data:
            embedding = self.embedding_model.encode(item["text"]).tolist()
            points.append(
                PointStruct(
                    id=item["id"],
                    vector=embedding,
                    payload={
                        "text": item["text"],
                        "metadata": item["metadata"]
                    }
                )
            )

        self.vector_db.upsert(
            collection_name=self.collection_name,
            points=points
        )
        logger.info(f"Generated embeddings for {len(points)} documents")

    def hybrid_search(self, query: str, top_k: int = 5):
        results = []
        query_embedding = self.embedding_model.encode(query).tolist()
        vector_results = self.vector_db.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k
        )

        for result in vector_results:
            results.append({
                "text": result.payload["text"],
                "metadata": result.payload["metadata"],
                "score": result.score,
                "type": "vector"
            })

        if "average" in query.lower() or "total" in query.lower():
            sql_context = "Daily KPIs show average fare is $25.30, total trips 1250, average distance 4.2 miles."
            results.append({
                "text": sql_context,
                "metadata": {"table": "gold.daily_kpis", "row_id": "aggregate"},
                "score": 0.8,
                "type": "sql"
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    def generate_answer(self, query: str, context):
        context_text = "\n".join([f"- {item['text']} (Source: {item['metadata']['table']})" 
                                for item in context])
        prompt = f"""Based on the following context from NYC taxi data, answer the question.

Context:
{context_text}

Question: {query}

Please provide a concise, accurate answer based only on the context provided. If the context doesn't contain enough information, say so.

Answer:"""
        try:
            response = ollama.generate(model='llama3', prompt=prompt)
            answer = response.get('response', '')
            avg_score = sum([item['score'] for item in context]) / len(context) if context else 0
            confidence = min(avg_score * 1.2, 0.95)
            sources = [f"{item['metadata']['table']}:{item['metadata'].get('row_id', 'N/A')}" 
                      for item in context]
            return {"answer": answer, "sources": sources, "confidence": round(confidence, 2)}
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return {"answer": "I apologize, but I'm unable to generate an answer at the moment.", "sources": [], "confidence": 0.0}

    def process_query(self, query: str, top_k: int = 5):
        context = self.hybrid_search(query, top_k)
        return self.generate_answer(query, context)
