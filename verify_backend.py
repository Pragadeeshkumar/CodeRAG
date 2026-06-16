import os
import shutil
from backend.parser import parse_code
from backend.chunker import HierarchicalChunker
from backend.embeddings import ConfigurableEmbedder
from backend.vector_db import VectorDBManager
from backend.retrieval import CodeRetrievalPipeline, CrossEncoderReRanker
from backend.llm import PluggableLLMFactory

# 1. Create Mock Workspace
MOCK_DIR = "./mock_workspace"
os.makedirs(MOCK_DIR, exist_ok=True)

python_code = """
import os
import sys

class UserAuthenticator:
    \"\"\"
    Authenticates system users.
    \"\"\"
    def __init__(self, db_conn):
        self.db = db_conn

    def login(self, username, password):
        \"\"\"
        Performs user authentication check.
        \"\"\"
        if username == "admin" and password == "secret":
            return {"status": "authenticated", "token": "jwt-token-xyz"}
        return {"status": "failed"}

def verify_token(token):
    if token == "jwt-token-xyz":
        return True
    return False
"""

js_code = """
// Authentication utility helper
const axios = require('axios');

function formatUser(user) {
    return {
        id: user.id,
        name: user.username.toUpperCase()
    };
}
"""

with open(os.path.join(MOCK_DIR, "auth.py"), "w", encoding="utf-8") as f:
    f.write(python_code)
    
with open(os.path.join(MOCK_DIR, "utils.js"), "w", encoding="utf-8") as f:
    f.write(js_code)

print("[OK] Created mock codebase files.")

# 2. Test Parser
print("\n--- Testing Code Parsers ---")
py_parsed = parse_code(python_code, "python")
print(f"Python classes: {[c['name'] for c in py_parsed['classes']]}")
print(f"Python functions: {[f['name'] for f in py_parsed['functions']]}")
print(f"Python imports: {len(py_parsed['imports'])}")

js_parsed = parse_code(js_code, "javascript")
print(f"JS functions: {[f['name'] for f in js_parsed['functions']]}")

# 3. Test Hierarchical Chunker
print("\n--- Testing Chunker ---")
py_chunks = HierarchicalChunker.generate_chunks("auth.py", "python", py_parsed, python_code)
for chunk in py_chunks:
    print(f"Chunk ID: {chunk['chunk_id']} | Type: {chunk['chunk_type']} | Parent: {chunk.get('parent_class') or 'None'}")

# 4. Test Embedding Generator
print("\n--- Testing Configurable Embedder (MiniLM) ---")
# Use MiniLM as it's the fastest to load
embedder = ConfigurableEmbedder("sentence-transformers/all-MiniLM-L6-v2")
chunk_texts = [c["content"] for c in py_chunks]
embeddings = embedder.embed_documents(chunk_texts)
print(f"Generated {len(embeddings)} embeddings of dimension {len(embeddings[0])}")

# 5. Test Vector Storage
print("\n--- Testing ChromaDB Store ---")
db_manager = VectorDBManager(persist_dir="./temp_chroma_db")
collection_name = "test_collection"
db_manager.reset_collection(collection_name)
db_manager.add_chunks(collection_name, py_chunks, embeddings)
print("Chunks saved to ChromaDB.")

# 6. Test Retrieval and Re-ranking
print("\n--- Testing Retrieval & Re-ranking ---")
re_ranker = CrossEncoderReRanker("cross-encoder/ms-marco-MiniLM-L-6-v2")
# Mock LLM since we don't have API keys yet in this shell verification
mock_llm = PluggableLLMFactory.get_llm("local", "llama3")

pipeline = CodeRetrievalPipeline(db_manager, embedder, re_ranker, mock_llm)
results = pipeline.retrieve(collection_name, "How does user login authenticate?", top_k=5, re_rank_k=2)

print(f"Top retrieved results count: {len(results)}")
for idx, res in enumerate(results):
    print(f"Rank {idx+1}: {res['id']} (Re-rank Score: {res.get('re_rank_score', 0):.4f})")

# Clean up
print("\n--- Cleaning up temporary directories ---")
try:
    if os.path.exists(MOCK_DIR):
        shutil.rmtree(MOCK_DIR)
    if os.path.exists("./temp_chroma_db"):
        shutil.rmtree("./temp_chroma_db")
except Exception as e:
    print(f"Cleanup warning (non-fatal): {e}")
print("[OK] Verification completed successfully!")
