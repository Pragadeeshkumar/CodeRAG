import chromadb
from typing import List, Dict, Any, Optional
import os

class VectorDBManager:
    """
    Manages ChromaDB vector collections, indexation, similarity search,
    and metadata filtering.
    """
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        
    def add_chunks(self, collection_name: str, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """Adds a list of code chunks and their embeddings to the specified collection."""
        if not chunks:
            return
            
        collection = self.client.get_or_create_collection(name=collection_name)
        
        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["content"] for chunk in chunks]
        
        # Flatten metadata for ChromaDB compatibility (no nested structures)
        metadatas = []
        for chunk in chunks:
            metadatas.append({
                "file_path": chunk["file_path"],
                "language": chunk["language"],
                "chunk_type": chunk["chunk_type"],
                "class_name": chunk.get("class_name") or "",
                "function_name": chunk.get("function_name") or "",
                "parent_class": chunk.get("parent_class") or "",
                "summary": chunk.get("summary") or ""
            })
            
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def similarity_search(
        self, 
        collection_name: str, 
        query_embedding: List[float], 
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Performs semantic similarity search with optional metadata filtering."""
        try:
            collection = self.client.get_collection(name=collection_name)
        except Exception:
            # Collection does not exist yet
            return []
            
        # ChromaDB query returns Dict with keys: 'ids', 'distances', 'metadatas', 'documents'
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )
        
        formatted_results = []
        if results and results["ids"] and len(results["ids"][0]) > 0:
            for idx in range(len(results["ids"][0])):
                formatted_results.append({
                    "id": results["ids"][0][idx],
                    "distance": results["distances"][0][idx] if results["distances"] else 0.0,
                    "metadata": results["metadatas"][0][idx],
                    "content": results["documents"][0][idx]
                })
                
        return formatted_results

    def delete_collection(self, collection_name: str) -> None:
        """Deletes the specified collection."""
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass

    def reset_collection(self, collection_name: str) -> None:
        """Deletes and recreates a collection."""
        self.delete_collection(collection_name)
        self.client.get_or_create_collection(name=collection_name)
