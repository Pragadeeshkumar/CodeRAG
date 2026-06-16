import streamlit as st
import httpx
import os
import pandas as pd
import matplotlib.pyplot as plt

# Page Configurations
st.set_page_config(
    page_title="CodeRAG | Code Understanding & Documentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #090714 0%, #110d24 50%, #030208 100%);
        color: #e2e8f0;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(45deg, #9333ea, #ec4899, #2563eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.07);
        padding: 20px;
        backdrop-filter: blur(12px);
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    }
    
    .glass-card-header {
        font-weight: 600;
        font-size: 1.25rem;
        color: #f1f5f9;
        margin-bottom: 15px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 8px;
    }
    
    .chat-bubble {
        padding: 12px 18px;
        border-radius: 16px;
        margin-bottom: 12px;
        max-width: 85%;
        line-height: 1.5;
    }
    
    .chat-user {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 2px;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3);
    }
    
    .chat-assistant {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.07);
        color: #f1f5f9;
        margin-right: auto;
        border-bottom-left-radius: 2px;
    }
    
    .code-ref-card {
        background: rgba(59, 130, 246, 0.04);
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 12px;
        margin-top: 10px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }
    
    .badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.08);
        color: #cbd5e1;
        margin-right: 6px;
    }
    
    .badge-py { border: 1px solid #3b82f6; color: #60a5fa; }
    .badge-js { border: 1px solid #eab308; color: #facc15; }
    .badge-java { border: 1px solid #ef4444; color: #f87171; }
    
</style>
""", unsafe_allow_html=True)

# App Title
st.markdown("<div class='main-title'>🧠 CodeRAG Studio</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Advanced Codebase Understanding and Semantic Retrival System</div>", unsafe_allow_html=True)

# Initialize Session States
if "repo_id" not in st.session_state:
    st.session_state.repo_id = None
if "repo_name" not in st.session_state:
    st.session_state.repo_name = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = 0
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary_data" not in st.session_state:
    st.session_state.summary_data = None
if "doc_data" not in st.session_state:
    st.session_state.doc_data = {}

BACKEND_URL = "http://localhost:8000"

# Sidebar - Settings & Indexing
with st.sidebar:
    st.markdown("### ⚙️ System Configurations")
    
    # LLM Settings
    st.markdown("#### LLM Provider")
    llm_provider = st.selectbox("Select Provider", ["Gemini", "Local (Ollama/LM Studio)"])
    
    if llm_provider == "Gemini":
        gemini_model = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"])
        api_key = st.text_input("Gemini API Key", type="password", value=os.environ.get("GEMINI_API_KEY", ""))
        base_url = None
    else:
        gemini_model = st.text_input("Local Model Name", value="llama3")
        base_url = st.text_input("Local API URL", value="http://localhost:11434/v1")
        api_key = st.text_input("API Key (if required)", type="password", value="ollama")

    st.markdown("---")
    
    # Embedding Model Settings
    st.markdown("#### Embedding Configuration")
    embedding_model = st.selectbox("Select Embedder", [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-large-en-v1.5",
        "microsoft/codebert-base"
    ])
    
    st.markdown("---")
    
    # Ingestion Forms
    st.markdown("### 📥 Repository Ingestion")
    ingest_type = st.radio("Upload Source", ["GitHub URL", "Local Directory", "ZIP File"])
    
    ingest_success = False
    
    if ingest_type == "GitHub URL":
        git_url = st.text_input("GitHub URL", placeholder="https://github.com/username/repo")
        if st.button("🚀 Index Repository", use_container_width=True):
            if not git_url:
                st.warning("Please enter a GitHub repository URL.")
            else:
                with st.spinner("Cloning and parsing repository..."):
                    try:
                        res = httpx.post(f"{BACKEND_URL}/upload", data={
                            "github_url": git_url,
                            "embedding_model": embedding_model
                        }, timeout=300.0)
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state.repo_id = data["repo_id"]
                            st.session_state.repo_name = data["repo_name"]
                            st.session_state.indexed_files = data["files_indexed"]
                            st.session_state.chunks_count = data["chunks_created"]
                            st.success(f"Indexed {data['repo_name']} successfully!")
                            ingest_success = True
                        else:
                            st.error(f"Error: {res.json()['detail']}")
                    except Exception as e:
                        st.error(f"Failed to connect to backend: {e}")
                        
    elif ingest_type == "Local Directory":
        local_path = st.text_input("Local Folder Path", placeholder="E:\\projects\\my-app")
        if st.button("🚀 Index Directory", use_container_width=True):
            if not local_path:
                st.warning("Please specify a directory path.")
            else:
                with st.spinner("Analyzing and parsing directory..."):
                    try:
                        res = httpx.post(f"{BACKEND_URL}/upload", data={
                            "local_path": local_path,
                            "embedding_model": embedding_model
                        }, timeout=300.0)
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state.repo_id = data["repo_id"]
                            st.session_state.repo_name = data["repo_name"]
                            st.session_state.indexed_files = data["files_indexed"]
                            st.session_state.chunks_count = data["chunks_created"]
                            st.success("Repository indexed!")
                            ingest_success = True
                        else:
                            st.error(f"Error: {res.json()['detail']}")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
                        
    else: # ZIP file
        zip_file = st.file_uploader("Upload repository ZIP", type=["zip"])
        if st.button("🚀 Index ZIP File", use_container_width=True):
            if not zip_file:
                st.warning("Please upload a ZIP file.")
            else:
                with st.spinner("Extracting and parsing ZIP contents..."):
                    try:
                        files = {"zip_file": (zip_file.name, zip_file.getvalue(), "application/zip")}
                        res = httpx.post(
                            f"{BACKEND_URL}/upload", 
                            data={"embedding_model": embedding_model}, 
                            files=files, 
                            timeout=300.0
                        )
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state.repo_id = data["repo_id"]
                            st.session_state.repo_name = data["repo_name"]
                            st.session_state.indexed_files = data["files_indexed"]
                            st.session_state.chunks_count = data["chunks_created"]
                            st.success("ZIP Indexed successfully!")
                            ingest_success = True
                        else:
                            st.error(f"Error: {res.json()['detail']}")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")
                        
    # Reset summaries and chats if a new ingestion occurs
    if ingest_success:
        st.session_state.chat_history = []
        st.session_state.summary_data = None
        st.session_state.doc_data = {}

# Main Content Layout
if not st.session_state.repo_id:
    st.markdown("""
    <div class='glass-card' style='text-align: center; padding: 40px;'>
        <h3>👋 Welcome to CodeRAG Studio</h3>
        <p style='color: #94a3b8;'>To get started, configure your LLM model in the sidebar and connect a repository.</p>
        <p style='font-size: 0.9rem; color: #64748b;'>We support local folders, ZIP archives, and direct GitHub cloning.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    # Repository Statistics Header
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"<div class='glass-card' style='text-align: center;'><strong>📦 Repository</strong><br/>{st.session_state.repo_name}</div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='glass-card' style='text-align: center;'><strong>📄 Scanned Files</strong><br/>{st.session_state.indexed_files}</div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='glass-card' style='text-align: center;'><strong>🧩 Chunks Ingested</strong><br/>{st.session_state.chunks_count}</div>", unsafe_allow_html=True)
    with col4:
        st.markdown(f"<div class='glass-card' style='text-align: center;'><strong>🕸️ Embeddings</strong><br/>{embedding_model.split('/')[-1]}</div>", unsafe_allow_html=True)

    # Creating Workspace Tabs
    tab_chat, tab_arch, tab_doc, tab_eval = st.tabs([
        "💬 Workspace Chat", 
        "🏛️ Architecture & Modules", 
        "📄 Auto-Documentation", 
        "📊 Model Benchmarking"
    ])
    
    # -------------------------------------------------------------
    # Tab 1: Workspace Chat
    # -------------------------------------------------------------
    with tab_chat:
        st.markdown("### 💬 Ask Questions about your Codebase")
        st.markdown("Get structural code explanations, trace function execution flow, and debug issues.")
        
        chat_container = st.container(height=400)
        with chat_container:
            for chat in st.session_state.chat_history:
                role_class = "chat-user" if chat["role"] == "user" else "chat-assistant"
                st.markdown(f"<div class='chat-bubble {role_class}'>{chat['content']}</div>", unsafe_allow_html=True)
                
                # If there are references, render them nicely
                if chat["role"] == "assistant" and "references" in chat:
                    with st.expander("📍 Retrieved Code References"):
                        for ref in chat["references"]:
                            st.markdown(
                                f"<div class='code-ref-card'>"
                                f"<strong>File:</strong> {ref['file_path']} | "
                                f"<strong>Symbol:</strong> {ref['function_name'] or ref['class_name'] or 'global'} | "
                                f"<strong>Re-rank Score:</strong> {ref['re_rank_score']:.4f}<br/>"
                                f"<code>{ref['preview'].replace('<', '&lt;').replace('>', '&gt;')}</code>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
        
        # User input field
        query = st.chat_input("Explain the database structure... / What does login() do?")
        if query:
            # Display user message in chat container
            st.session_state.chat_history.append({"role": "user", "content": query})
            
            with st.spinner("Thinking..."):
                try:
                    payload = {
                        "repo_id": st.session_state.repo_id,
                        "query": query,
                        "embedding_model": embedding_model,
                        "provider": "gemini" if llm_provider == "Gemini" else "local",
                        "model_name": gemini_model,
                        "api_key": api_key,
                        "base_url": base_url
                    }
                    res = httpx.post(f"{BACKEND_URL}/chat", json=payload, timeout=120.0)
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": data["answer"],
                            "references": data["references"]
                        })
                        st.rerun()
                    else:
                        st.error(f"Chat error: {res.json()['detail']}")
                except Exception as e:
                    st.error(f"Chat connection failed: {e}")
                    
    # -------------------------------------------------------------
    # Tab 2: Architecture & Modules
    # -------------------------------------------------------------
    with tab_arch:
        st.markdown("### 🏛️ Repository Architecture Breakdown")
        
        if st.button("🔍 Generate Architectural Summary", use_container_width=True) or st.session_state.summary_data:
            if not st.session_state.summary_data:
                with st.spinner("Analyzing codebase structure and categorization..."):
                    try:
                        payload = {
                            "repo_id": st.session_state.repo_id,
                            "provider": "gemini" if llm_provider == "Gemini" else "local",
                            "model_name": gemini_model,
                            "api_key": api_key,
                            "base_url": base_url
                        }
                        res = httpx.post(f"{BACKEND_URL}/summary", json=payload, timeout=120.0)
                        if res.status_code == 200:
                            st.session_state.summary_data = res.json()
                        else:
                            st.error(f"Failed to generate architecture: {res.json()['detail']}")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
            
            if st.session_state.summary_data:
                data = st.session_state.summary_data
                
                # Show Categorized Components
                st.markdown("#### 📁 File Categorization Breakdown")
                cats = data.get("categories", {})
                
                cols = st.columns(len(cats))
                for idx, (cat, paths) in enumerate(cats.items()):
                    with cols[idx]:
                        st.markdown(
                            f"<div class='glass-card' style='height: 150px; text-align: center; overflow-y: auto;'>"
                            f"<strong>{cat}</strong><br/>"
                            f"<span style='font-size: 1.5rem; color:#a78bfa;'>{len(paths)}</span> files"
                            f"</div>",
                            unsafe_allow_html=True
                        )
                
                # Summaries
                col_left, col_right = st.columns(2)
                with col_left:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("##### 💡 High-Level Summary")
                    st.write(data.get("high_level"))
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("##### 📦 Component Breakdown")
                    st.write(data.get("components"))
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                with col_right:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("##### 🏗️ System Architecture Summary")
                    st.write(data.get("architecture"))
                    st.markdown("</div>", unsafe_allow_html=True)
                    
    # -------------------------------------------------------------
    # Tab 3: Auto-Documentation
    # -------------------------------------------------------------
    with tab_doc:
        st.markdown("### 📄 Automated Codebase Documentation Generator")
        st.markdown("Generate markdown summaries of endpoints, function details, or a general system README.")
        
        doc_type = st.selectbox("Documentation Level", ["Project README", "API Documentation", "Function Reference"])
        doc_key = doc_type.lower().replace(" ", "_")
        
        if st.button("✍️ Generate Document", use_container_width=True):
            with st.spinner("Generating document block..."):
                try:
                    payload = {
                        "repo_id": st.session_state.repo_id,
                        "doc_type": "api" if "api" in doc_key else "function" if "function" in doc_key else "project",
                        "provider": "gemini" if llm_provider == "Gemini" else "local",
                        "model_name": gemini_model,
                        "api_key": api_key,
                        "base_url": base_url
                    }
                    res = httpx.post(f"{BACKEND_URL}/documentation", json=payload, timeout=120.0)
                    if res.status_code == 200:
                        st.session_state.doc_data[doc_key] = res.json()["documentation"]
                    else:
                        st.error(f"Doc gen error: {res.json()['detail']}")
                except Exception as e:
                    st.error(f"Documentation failed: {e}")
                    
        if doc_key in st.session_state.doc_data:
            doc_content = st.session_state.doc_data[doc_key]
            
            st.markdown("---")
            st.download_button(
                label="📥 Download Markdown Document",
                data=doc_content,
                file_name=f"{doc_key}_doc.md",
                mime="text/markdown"
            )
            
            st.markdown(doc_content)
            
    # -------------------------------------------------------------
    # Tab 4: Model Benchmarking
    # -------------------------------------------------------------
    with tab_doc:
        pass # Reserved space
        
    with tab_eval:
        st.markdown("### 📊 Embedding Model Performance Benchmarking")
        st.markdown("Compare retrieval precision, recall, and search latency across different models (MiniLM, BGE, and CodeBERT).")
        
        if st.button("⚖️ Run Benchmark Suite", use_container_width=True):
            with st.spinner("Generating QA test set and running search benchmarks..."):
                try:
                    payload = {
                        "repo_id": st.session_state.repo_id,
                        "provider": "gemini" if llm_provider == "Gemini" else "local",
                        "model_name": gemini_model,
                        "api_key": api_key,
                        "base_url": base_url
                    }
                    res = httpx.post(f"{BACKEND_URL}/evaluate", json=payload, timeout=240.0)
                    if res.status_code == 200:
                        eval_data = res.json()
                        results = eval_data["results"]
                        
                        df = pd.DataFrame(results)
                        
                        # Display Statistics Table
                        st.markdown(f"**Indexed QA Test Cases Generated:** {eval_data['dataset_size']}")
                        st.dataframe(df.set_index("model_name"), use_container_width=True)
                        
                        # Graph Plotting
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                        
                        # Theme Matplotlib for Premium Visual
                        fig.patch.set_facecolor('#0f0c1b')
                        ax1.set_facecolor('#15102a')
                        ax2.set_facecolor('#15102a')
                        
                        ax1.spines['bottom'].set_color('#475569')
                        ax1.spines['left'].set_color('#475569')
                        ax1.spines['top'].set_color('none')
                        ax1.spines['right'].set_color('none')
                        ax1.xaxis.label.set_color('#94a3b8')
                        ax1.yaxis.label.set_color('#94a3b8')
                        ax1.tick_params(colors='#94a3b8')
                        
                        ax2.spines['bottom'].set_color('#475569')
                        ax2.spines['left'].set_color('#475569')
                        ax2.spines['top'].set_color('none')
                        ax2.spines['right'].set_color('none')
                        ax2.xaxis.label.set_color('#94a3b8')
                        ax2.yaxis.label.set_color('#94a3b8')
                        ax2.tick_params(colors='#94a3b8')
                        
                        # Plot 1: Precision vs Recall
                        x = range(len(df))
                        ax1.bar([i - 0.2 for i in x], df["precision"], width=0.4, label="Precision", color="#a78bfa")
                        ax1.bar([i + 0.2 for i in x], df["recall"], width=0.4, label="Recall", color="#3b82f6")
                        ax1.set_xticks(x)
                        ax1.set_xticklabels(df["model_name"])
                        ax1.set_title("Retrieval Precision vs Recall", color="#f1f5f9", fontsize=12, pad=10)
                        ax1.legend(facecolor='#110d24', edgecolor='#334155', labelcolor='#e2e8f0')
                        ax1.set_ylim(0, 1.1)
                        
                        # Plot 2: Average Latency
                        ax2.bar(df["model_name"], df["avg_latency_ms"], color="#ec4899", width=0.5)
                        ax2.set_ylabel("Latency (ms)")
                        ax2.set_title("Average Retrieval Latency (lower is better)", color="#f1f5f9", fontsize=12, pad=10)
                        
                        st.pyplot(fig)
                        
                    else:
                        st.error(f"Evaluation failed: {res.json()['detail']}")
                except Exception as e:
                    st.error(f"Benchmark connection failed: {e}")
