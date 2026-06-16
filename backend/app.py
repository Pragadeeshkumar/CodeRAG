import os
import shutil
import uuid
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.ingestion import clone_github_repo, extract_zip, scan_repository
from backend.parser import parse_code
from backend.chunker import HierarchicalChunker
from backend.embeddings import ConfigurableEmbedder
from backend.vector_db import VectorDBManager
from backend.retrieval import CodeRetrievalPipeline, CrossEncoderReRanker
from backend.llm import PluggableLLMFactory
from backend.features import RepositoryAnalyzer
from backend.evaluation import RAGEvaluator

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="CodeRAG API Backend", version="1.0.0")

# Enable CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
async def read_index():
    return FileResponse("frontend/index.html")

UPLOAD_DIR = "./uploaded_repos"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Cache managers and models to optimize memory/loading latency
DB_MANAGER = VectorDBManager(persist_dir="./chroma_db")
EMBEDDER_CACHE = {}
RE_RANKER = None

# In-memory storage for active indexed repositories metadata
ACTIVE_REPOS = {}

def get_embedder(model_name: str) -> ConfigurableEmbedder:
    if model_name not in EMBEDDER_CACHE:
        # Load embedding model
        EMBEDDER_CACHE[model_name] = ConfigurableEmbedder(model_name)
    return EMBEDDER_CACHE[model_name]

def get_re_ranker() -> CrossEncoderReRanker:
    global RE_RANKER
    if RE_RANKER is None:
        RE_RANKER = CrossEncoderReRanker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return RE_RANKER

class ChatRequest(BaseModel):
    repo_id: str
    query: str
    embedding_model: str = "microsoft/codebert-base"
    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash-lite"
    api_key: Optional[str] = None
    base_url: Optional[str] = None

class SummaryRequest(BaseModel):
    repo_id: str
    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash-lite"
    api_key: Optional[str] = None
    base_url: Optional[str] = None

class DocRequest(BaseModel):
    repo_id: str
    doc_type: str = "project" # api, function, project
    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash-lite"
    api_key: Optional[str] = None
    base_url: Optional[str] = None

class EvalRequest(BaseModel):
    repo_id: str
    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash-lite"
    api_key: Optional[str] = None
    base_url: Optional[str] = None

@app.post("/upload")
async def upload_repository(
    github_url: Optional[str] = Form(None),
    zip_file: Optional[UploadFile] = File(None),
    local_path: Optional[str] = Form(None),
    embedding_model: str = Form("microsoft/codebert-base")
):
    repo_id = str(uuid.uuid4())[:8]
    dest_path = os.path.join(UPLOAD_DIR, repo_id)
    
    try:
        # 1. Ingestion
        if github_url:
            clone_github_repo(github_url, dest_path)
            repo_name = github_url.split("/")[-1].replace(".git", "")
        elif zip_file:
            zip_dest = os.path.join(UPLOAD_DIR, f"{repo_id}.zip")
            with open(zip_dest, "wb") as f:
                f.write(await zip_file.read())
            extract_zip(zip_dest, dest_path)
            os.remove(zip_dest)
            repo_name = zip_file.filename.replace(".zip", "")
        elif local_path:
            if not os.path.exists(local_path):
                raise HTTPException(status_code=400, detail="Local path does not exist.")
            shutil.copytree(local_path, dest_path, ignore=shutil.ignore_patterns(".git", "venv", "node_modules"))
            repo_name = os.path.basename(local_path.rstrip("/\\"))
        else:
            raise HTTPException(status_code=400, detail="Provide either github_url, zip_file, or local_path.")

        # 2. Scanning
        scanned_files = scan_repository(dest_path)
        if not scanned_files:
            raise HTTPException(status_code=400, detail="No supported source code files found in repository.")
            
        # 3. Parsing & Chunking
        all_chunks = []
        parsed_files = []
        
        for file_data in scanned_files:
            parsed = parse_code(file_data["content"], file_data["language"])
            file_data["parsed_data"] = parsed
            parsed_files.append(file_data)
            
            # Generate hierarchical chunks
            chunks = HierarchicalChunker.generate_chunks(
                file_path=file_data["rel_path"],
                language=file_data["language"],
                parsed_data=parsed,
                content=file_data["content"]
            )
            all_chunks.extend(chunks)

        # 4. Vector DB Storage
        embedder = get_embedder(embedding_model)
        chunk_texts = [c["content"] for c in all_chunks]
        embeddings = embedder.embed_documents(chunk_texts)
        
        collection_name = f"repo_{repo_id}"
        DB_MANAGER.reset_collection(collection_name)
        DB_MANAGER.add_chunks(collection_name, all_chunks, embeddings)
        
        # Save metadata for this repo session
        ACTIVE_REPOS[repo_id] = {
            "repo_id": repo_id,
            "name": repo_name,
            "path": dest_path,
            "files": parsed_files,
            "chunk_count": len(all_chunks),
            "collection_name": collection_name
        }
        
        return {
            "repo_id": repo_id,
            "repo_name": repo_name,
            "files_indexed": len(scanned_files),
            "chunks_created": len(all_chunks),
            "status": "success"
        }
        
    except Exception as e:
        # Clean up on error
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: ChatRequest):
    if request.repo_id not in ACTIVE_REPOS:
        raise HTTPException(status_code=404, detail="Repository not indexed or expired.")
        
    repo_meta = ACTIVE_REPOS[request.repo_id]
    collection_name = repo_meta["collection_name"]
    
    try:
        # Get components
        embedder = get_embedder(request.embedding_model)
        re_ranker = get_re_ranker()
        llm = PluggableLLMFactory.get_llm(
            provider=request.provider,
            model_name=request.model_name,
            api_key=request.api_key,
            base_url=request.base_url
        )
        
        pipeline = CodeRetrievalPipeline(DB_MANAGER, embedder, re_ranker, llm)
        
        # Retrieve context code
        retrieved_contexts = pipeline.retrieve(
            collection_name=collection_name,
            query=request.query,
            top_k=12,
            re_rank_k=5
        )
        
        # Build prompt context
        context_str = ""
        for idx, doc in enumerate(retrieved_contexts):
            context_str += f"--- Code Snippet {idx+1} (Re-rank Score: {doc.get('re_rank_score', 0):.4f}) ---\n"
            context_str += doc["content"] + "\n\n"
            
        system_instruction = (
            "You are an expert AI Software Engineer. Your task is to explain and answer technical questions "
            "about the user's software codebase using only the provided code context.\n"
            "Analyze the code structure, execution path, imports, and variables.\n"
            "Be precise, show relevant snippets where appropriate, and cite the source file paths."
        )
        
        prompt = (
            f"Context Code Snippets:\n{context_str}\n"
            f"User Question: {request.query}\n\n"
            f"Generate a clear, detailed, and accurate markdown response using the context above:"
        )
        
        answer = llm.generate(prompt, system_instruction=system_instruction)
        
        # Clean references list for UI
        references = []
        for doc in retrieved_contexts:
            references.append({
                "file_path": doc["metadata"].get("file_path"),
                "chunk_type": doc["metadata"].get("chunk_type"),
                "class_name": doc["metadata"].get("class_name"),
                "function_name": doc["metadata"].get("function_name"),
                "re_rank_score": doc.get("re_rank_score", 0.0),
                "preview": doc["content"][:400]
            })
            
        return {
            "answer": answer,
            "references": references
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/summary")
async def summary(request: SummaryRequest):
    if request.repo_id not in ACTIVE_REPOS:
        raise HTTPException(status_code=404, detail="Repository not indexed or expired.")
        
    repo_meta = ACTIVE_REPOS[request.repo_id]
    files = repo_meta["files"]
    
    try:
        llm = PluggableLLMFactory.get_llm(
            provider=request.provider,
            model_name=request.model_name,
            api_key=request.api_key,
            base_url=request.base_url
        )
        
        analyzer = RepositoryAnalyzer(llm)
        categories = analyzer.categorize_architecture(files)
        summaries = analyzer.generate_repository_summary(files, categories)
        
        return {
            "categories": categories,
            **summaries
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/documentation")
async def documentation(request: DocRequest):
    if request.repo_id not in ACTIVE_REPOS:
        raise HTTPException(status_code=404, detail="Repository not indexed or expired.")
        
    repo_meta = ACTIVE_REPOS[request.repo_id]
    files = repo_meta["files"]
    
    try:
        llm = PluggableLLMFactory.get_llm(
            provider=request.provider,
            model_name=request.model_name,
            api_key=request.api_key,
            base_url=request.base_url
        )
        
        analyzer = RepositoryAnalyzer(llm)
        categories = analyzer.categorize_architecture(files)
        doc = analyzer.generate_documentation(request.doc_type, files, categories)
        
        return {
            "documentation": doc
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate")
async def evaluate(request: EvalRequest):
    if request.repo_id not in ACTIVE_REPOS:
        raise HTTPException(status_code=404, detail="Repository not indexed or expired.")
        
    repo_meta = ACTIVE_REPOS[request.repo_id]
    files = repo_meta["files"]
    collection_name = repo_meta["collection_name"]
    
    try:
        llm = PluggableLLMFactory.get_llm(
            provider=request.provider,
            model_name=request.model_name,
            api_key=request.api_key,
            base_url=request.base_url
        )
        
        re_ranker = get_re_ranker()
        evaluator = RAGEvaluator(llm, DB_MANAGER, re_ranker)
        
        # 1. Generate QA evaluation set
        eval_dataset = evaluator.generate_eval_dataset(files, num_cases=5)
        if not eval_dataset:
            raise HTTPException(status_code=400, detail="Codebase is too small or has no functions to evaluate.")
            
        # 2. Evaluate all 3 target models
        models_to_test = {
            "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
            "BGE": "BAAI/bge-large-en-v1.5",
            "CodeBERT": "microsoft/codebert-base"
        }
        
        comparison_results = []
        for name, path in models_to_test.items():
            embedder = get_embedder(path)
            
            # Since evaluate requires indexing the collection with this model,
            # we re-index the collection temporarily for evaluation
            # Gather all chunks
            all_chunks = []
            for file_data in files:
                chunks = HierarchicalChunker.generate_chunks(
                    file_path=file_data["rel_path"],
                    language=file_data["language"],
                    parsed_data=file_data["parsed_data"],
                    content=file_data["content"]
                )
                all_chunks.extend(chunks)
                
            temp_collection_name = f"eval_{name}_{request.repo_id}"
            DB_MANAGER.reset_collection(temp_collection_name)
            embeddings = embedder.embed_documents([c["content"] for c in all_chunks])
            DB_MANAGER.add_chunks(temp_collection_name, all_chunks, embeddings)
            
            # Run pipeline evaluation
            metrics = evaluator.evaluate_pipeline(
                eval_cases=eval_dataset,
                embedder=embedder,
                collection_name=temp_collection_name
            )
            
            # Clean up temporary collection
            DB_MANAGER.delete_collection(temp_collection_name)
            
            comparison_results.append({
                "model_name": name,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "avg_latency_ms": metrics["avg_latency_ms"]
            })
            
        return {
            "dataset_size": len(eval_dataset),
            "results": comparison_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
