import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict, Any

class ConfigurableEmbedder:
    """
    Configurable embedding layer that supports:
    - CodeBERT (microsoft/codebert-base)
    - Jina Code (jinaai/jina-embeddings-v2-base-code)
    - BGE (BAAI/bge-large-en-v1.5)
    - MiniLM (sentence-transformers/all-MiniLM-L6-v2)
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Jina requires trust_remote_code=True
        trust_remote = "jina" in model_name.lower()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote).to(self.device)
        self.model.eval()

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def embed_documents(self, texts: List[str], max_length: int = 512) -> List[List[float]]:
        """Generates embeddings for a list of document strings."""
        if not texts:
            return []
            
        embeddings = []
        # Process in batches of 16 to avoid GPU memory overflow
        batch_size = 16
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded_input = self.tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=max_length, 
                return_tensors='pt'
            ).to(self.device)
            
            with torch.no_grad():
                model_output = self.model(**encoded_input)
                # Compute token embeddings
                batch_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
                # Normalize embeddings
                batch_embeddings = torch.nn.functional.normalize(batch_embeddings, p=2, dim=1)
                embeddings.extend(batch_embeddings.cpu().numpy().tolist())
                
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Generates embedding for a single query string."""
        return self.embed_documents([text])[0]
