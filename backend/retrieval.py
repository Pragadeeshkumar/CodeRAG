import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Any, Optional
from backend.embeddings import ConfigurableEmbedder
from backend.vector_db import VectorDBManager
from backend.llm import BaseLLM

class CrossEncoderReRanker:
    """Uses a cross-encoder model to re-rank retrieved documents relative to the query."""
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def re_rank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not documents:
            return []
            
        pairs = [[query, doc["content"]] for doc in documents]
        
        # Tokenize pair inputs
        features = self.tokenizer(
            pairs, 
            padding=True, 
            truncation=True, 
            max_length=512, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            logits = self.model(**features).logits
            # For cross-encoder, logits is typically of shape [batch_size, 1] or [batch_size]
            if len(logits.shape) > 1 and logits.shape[1] == 1:
                scores = logits.squeeze(-1)
            else:
                scores = logits[:, 0] if logits.shape[1] > 1 else logits.squeeze()
                
            # Handle single document edge case
            if len(documents) == 1:
                scores = torch.tensor([scores.item()])
                
            scores_list = scores.cpu().numpy().tolist()
            
        for idx, score in enumerate(scores_list):
            documents[idx]["re_rank_score"] = float(score)
            
        # Sort descending by re-rank score
        documents.sort(key=lambda x: x["re_rank_score"], reverse=True)
        return documents[:top_k]

class MultiQueryGenerator:
    """Generates search query variations to cover different naming conventions."""
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def generate_queries(self, query: str) -> List[str]:
        prompt = (
            f"You are an AI developer assistant.\n"
            f"Generate 3 to 4 technical search query variations (keywords, concepts, API calls) "
            f"to retrieve relevant code files for the following user question.\n"
            f"Format: Output each query variation on a separate line. Do NOT include numbers, prefix bullets, or explanations.\n\n"
            f"User Question: {query}\n"
            f"Queries:"
        )
        try:
            res = self.llm.generate(prompt)
            # Filter and clean lines
            queries = [line.strip().lstrip('*-0123456789. ') for line in res.splitlines() if line.strip()]
            # Include original query
            if query not in queries:
                queries.insert(0, query)
            return queries[:5]
        except Exception as e:
            print(f"Error in MultiQuery generation: {e}")
            return [query]

class CodeRetrievalPipeline:
    """
    Orchestrates:
    - Multi-query expansion
    - ChromaDB search using ConfigurableEmbedder
    - Parent Document context expansion
    - Cross-Encoder Re-ranking
    """
    def __init__(
        self, 
        vector_db: VectorDBManager, 
        embedder: ConfigurableEmbedder, 
        re_ranker: CrossEncoderReRanker,
        llm: BaseLLM
    ):
        self.vector_db = vector_db
        self.embedder = embedder
        self.re_ranker = re_ranker
        self.multi_query_gen = MultiQueryGenerator(llm)

    def retrieve(
        self, 
        collection_name: str, 
        query: str, 
        top_k: int = 15,
        re_rank_k: int = 5,
        where_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        # 1. Multi-Query generation
        queries = self.multi_query_gen.generate_queries(query)
        
        # 2. Retrieve candidates for each query
        candidates_map = {}
        for q in queries:
            q_emb = self.embedder.embed_query(q)
            results = self.vector_db.similarity_search(
                collection_name=collection_name,
                query_embedding=q_emb,
                n_results=top_k,
                where=where_filter
            )
            for res in results:
                doc_id = res["id"]
                if doc_id not in candidates_map:
                    candidates_map[doc_id] = res
                else:
                    # Update similarity distance (keep smaller distance i.e. higher similarity)
                    if res["distance"] < candidates_map[doc_id]["distance"]:
                        candidates_map[doc_id]["distance"] = res["distance"]
                        
        candidates = list(candidates_map.values())
        
        # 3. Parent Document Retrieval Context Expansion
        # If we matched a method or function chunk, retrieve parent class/file metadata
        expanded_docs = []
        for cand in candidates:
            meta = cand["metadata"]
            chunk_type = meta.get("chunk_type", "")
            
            # Keep original block details
            expanded_doc = {
                "id": cand["id"],
                "content": cand["content"],
                "metadata": meta,
                "distance": cand["distance"]
            }
            
            # Format expanded contextual header
            header = f"// File: {meta.get('file_path')}\n"
            if meta.get("language") == "python":
                header = f"# File: {meta.get('file_path')}\n"
                
            if chunk_type == "method" and meta.get("parent_class"):
                header += f"# Class Context: {meta.get('parent_class')}\n"
            elif chunk_type == "function" and meta.get("function_name"):
                header += f"# Function Context: {meta.get('function_name')}\n"
                
            expanded_doc["content"] = header + cand["content"]
            expanded_docs.append(expanded_doc)
            
        # 4. Re-ranking using Cross Encoder
        re_ranked = self.re_ranker.re_rank(query, expanded_docs, top_k=re_rank_k)
        return re_ranked
