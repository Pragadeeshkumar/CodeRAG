# CodeRAG: Technical & Use Case Architecture Guide

CodeRAG is an AI-powered repository intelligence system. It leverages a two-stage Retrieval-Augmented Generation (RAG) pipeline to analyze codebases and provide semantic search, interactive chat, architecture summaries, auto-documentation, and embedding benchmarking directly on raw source files.

---

## 🎯 Core Use Cases

### 1. Developer Onboarding & Code Navigation
* **Challenge:** Developers joining a new project waste days scanning files to build a mental model of the codebase architecture and flow.
* **Solution:** Users upload or clone a repository and instantly get:
  - **High-level summaries** of the project stack.
  - **Dynamic Mermaid.js diagrams** showing component interactions.
  - **Layer Classification** grouping files into Database, APIs, Helpers, etc.

### 2. Semantic Question Answering (CodeRAG Chat)
* **Challenge:** Keyword-based code searches (like `CTRL+F` or `git grep`) fail when developers search for concepts (e.g., "Where is authentication configured?") rather than exact code tokens.
* **Solution:** Uses dense code vector search combined with a Cross-Encoder re-ranker to retrieve conceptually relevant functions and files, allowing developers to query their workspace using natural language.

### 3. Automated Technical Documentation
* **Challenge:** Writing API specs and function reference manuals is tedious and docs quickly become outdated.
* **Solution:** Ingests structural symbol definitions and generates professional markdown documents (READMEs, REST API reference manuals, and function blueprints) on demand.

### 4. Embedding Layer Benchmarking
* **Challenge:** Different embedding models capture code syntax and semantics with varying levels of accuracy and latency.
* **Solution:** Features a test suite that auto-generates test QA evaluation pairs from your code's functions, benchmarking precision, recall, and search latencies across multiple models (e.g., MiniLM, BGE, and CodeBERT).

---

## 🏗️ Technical Architecture & Data Flow

CodeRAG Studio uses a FastAPI backend that handles ingestion, parsing, chunking, database storage, and retrieval orchestration, while a clean HTML5/CSS3/JS frontend displays the workspace.

```mermaid
graph TD
    subgraph Ingestion & Storage
        A[Git/ZIP/Local Path] --> B[Code Parser]
        B -->|Python AST / Tree-Sitter| C[Hierarchical Chunker]
        C --> D[Embedding Model: CodeBERT]
        D -->|Vector Indexing| E[(ChromaDB)]
    end

    subgraph Two-Stage Retrieval Pipeline
        F[User Query] --> G[Multi-Query Generator]
        G -->|Query Variations| H[Similarity Search]
        E -->|Candidate Retrieval| H
        H --> I[Parent Context Expansion]
        I --> J[Cross-Encoder Re-ranker]
    end

    subgraph Generation
        J -->|Top-K Code Context| K[LLM: Gemini / Ollama]
        K --> L[Answer & Citations]
    end
```

---

## 🛠️ Step-by-Step Pipeline Implementation

### 1. Ingestion (`backend/ingestion.py`)
Source repositories are cloned or unpacked into sandbox directories. Only supported code extensions (e.g., `.py`, `.js`, `.ts`, `.java`, `.cpp`, `.go`) are scanned. Virtual environments, build artifacts (`node_modules`), and version control metadata (`.git`) are filtered out.

### 2. Parsing (`backend/parser.py`)
Source files are parsed to extract structural code entities:
* **Python AST Parser:** Translates Python code into an Abstract Syntax Tree (AST), extracting imports, class scopes, function signatures, and docstrings.
* **Tree-Sitter Parser:** Employs tree-sitter grammars (via `tree-sitter-language-pack`) to analyze other programming languages, mapping definitions, classes, functions, and import blocks.
* **Regex Fallback Parser:** Provides lightweight token matching in case of syntax errors or unsupported languages.

### 3. Hierarchical Chunking (`backend/chunker.py`)
Traditional RAG models split text into arbitrary token lengths, which breaks code blocks and cuts function contexts in half. 

CodeRAG solves this using **logical hierarchical chunking**:
* Isolated chunks are created for class declarations, standalone functions, and class methods.
* Parent-child relationships are tracked, injecting parent class declarations and enclosing file headers into each individual snippet.

### 4. Embedding (`backend/embeddings.py`)
Code blocks are converted into 768-dimensional dense vector embeddings using **CodeBERT** (`microsoft/codebert-base`), a transformer model pre-trained on code search natural language queries and code tokens.

### 5. Vector Database Storage (`backend/vector_db.py`)
Embeddings and metadata are indexed in **ChromaDB**. Chunks are associated with structural tags (e.g., `file_path`, `language`, `start_line`, `end_line`, `parent_class`, `function_name`).

### 6. Retrieval & Context Selection (`backend/retrieval.py`)
A two-stage retrieval pipeline is used to find relevant code snippets:
1. **Multi-Query Expansion:** An LLM generates 3–4 conceptual permutations of the user's prompt (covering synonyms, keyword variations, and API calls) to maximize search recall.
2. **First-Stage Vector Search:** Embeds the queries and performs candidate searches against ChromaDB, deduplicating the closest vector matches.
3. **Parent Context Expansion:** Reconstructs parent context headers (e.g., wrapping target function chunks in their parent file details and class signatures) to ensure the LLM receives compile-friendly context.
4. **Second-Stage Re-ranking:** A Cross-Encoder model (**`cross-encoder/ms-marco-MiniLM-L-6-v2`**) evaluates the raw query against the expanded code snippets, outputting semantic relevance **logits** (negative logits represent weaker matches; scores closer to 0 or positive values indicate highly relevant matches).
5. **Context Selection:** The top 5 re-ranked contexts are selected and sent to the LLM.

### 7. Inference & Answer Generation (`backend/llm.py`)
The top re-ranked snippets are formatted alongside system prompts directing the LLM to write structured markdown answers and cite code references.
The system supports two LLM configurations:
* **Cloud API (Gemini):** Uses Google's `gemini-2.5-flash-lite` model, leveraging API keys from `.env` or input overrides.
* **Local Model (Ollama/LM Studio):** Executes queries locally using OpenAI-compatible endpoints (defaults to `deepseek-r1:1.5b` running on `http://localhost:11434/v1`).

---

## 💻 Tech Stack Directory

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Backend Framework** | FastAPI (Python) | High-performance async REST endpoints and static file server routing. |
| **Parsing Engine** | Python AST & Tree-Sitter | Extracts import syntax, classes, functions, and scopes. |
| **Vector Index** | ChromaDB | High-performance local embedding repository and metadata indexer. |
| **Embedding Engine** | HuggingFace Transformers | Runs `microsoft/codebert-base` for semantic code vector generation. |
| **Re-ranker Model** | SentenceTransformers | Runs `cross-encoder/ms-marco-MiniLM-L-6-v2` for relevance re-scoring. |
| **LLM Integration** | Google Generative AI & Ollama | Supports both Cloud APIs and Local model inferencing. |
| **Client UI** | Vanilla HTML5 / CSS3 / ES6 JS | Premium glassmorphism dark theme client interface. |
| **Charts & Graphs** | Chart.js | Renders latency and accuracy benchmark comparisons. |
| **Diagram Engine** | Mermaid.js | Renders system flow and dependency graphs. |
