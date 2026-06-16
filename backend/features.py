import os
import re
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
from backend.llm import BaseLLM
from backend.retrieval import CodeRetrievalPipeline

class RepositoryAnalyzer:
    """
    Implements advanced repository understanding features:
    - Function and Class explanation
    - Code flow tracing
    - Structural dependency analysis
    - Architecture detection
    - Automated documentation generation
    """
    def __init__(self, llm: BaseLLM, retrieval_pipeline: Optional[CodeRetrievalPipeline] = None):
        self.llm = llm
        self.retrieval_pipeline = retrieval_pipeline

    def explain_symbol(self, symbol_name: str, codebase_files: List[Dict[str, Any]], collection_name: str) -> str:
        """Explains a class or function by retrieving its definition and using the LLM."""
        code_snippet = ""
        symbol_metadata = {}
        
        # 1. Look up in scanned codebase files
        for file in codebase_files:
            # Check parsed classes/functions
            for cls in file.get("parsed_data", {}).get("classes", []):
                if cls["name"] == symbol_name:
                    code_snippet = cls["content"]
                    symbol_metadata = {"type": "class", "file": file["rel_path"]}
                    break
            if code_snippet:
                break
            for func in file.get("parsed_data", {}).get("functions", []):
                if func["name"] == symbol_name:
                    code_snippet = func["content"]
                    symbol_metadata = {"type": "function", "file": file["rel_path"], "class": func.get("class_name")}
                    break
            if code_snippet:
                break
                
        # 2. Fallback to vector search if not found directly
        if not code_snippet and self.retrieval_pipeline:
            results = self.retrieval_pipeline.retrieve(collection_name, f"def {symbol_name} or class {symbol_name}", top_k=3)
            if results:
                code_snippet = results[0]["content"]
                symbol_metadata = {"type": "retrieved", "file": results[0]["metadata"].get("file_path")}

        if not code_snippet:
            return f"Symbol '{symbol_name}' could not be found in the indexed repository."

        prompt = (
            f"You are a principal software engineer. Explain the following code block in detail.\n"
            f"Symbol Details: {symbol_metadata}\n\n"
            f"Code:\n```\n{code_snippet}\n```\n\n"
            f"Provide a structured explanation containing:\n"
            f"1. Purpose & Overview\n"
            f"2. Core Logic Explanation\n"
            f"3. Parameters & Return Types (if function)\n"
            f"4. Dependencies & Connections"
        )
        return self.llm.generate(prompt)

    def trace_code_flow(self, user_question: str, collection_name: str) -> str:
        """Traces the execution path/flow across files for a user flow (e.g. login)."""
        if not self.retrieval_pipeline:
            return "Retrieval pipeline is required to trace code flow."

        # Retrieve relevant functions/methods
        results = self.retrieval_pipeline.retrieve(
            collection_name=collection_name,
            query=user_question,
            top_k=10,
            re_rank_k=6
        )

        context_blocks = []
        for idx, res in enumerate(results):
            meta = res["metadata"]
            block = (
                f"Step Candidate {idx+1}:\n"
                f"File: {meta.get('file_path')}\n"
                f"Type: {meta.get('chunk_type')}\n"
                f"Name: {meta.get('function_name') or meta.get('class_name')}\n"
                f"Code:\n```\n{res['content']}\n```"
            )
            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks)

        prompt = (
            f"You are a technical architect explaining code execution flow.\n"
            f"Using the code snippets below, trace how the system executes the flow described in the question: '{user_question}'\n\n"
            f"Code Snippets:\n{context_str}\n\n"
            f"Provide a step-by-step trace showing:\n"
            f"- Which function is called first\n"
            f"- How arguments are passed and functions return\n"
            f"- What files are crossed during execution\n"
            f"- Use Markdown formatting and include simple ASCII text arrows if helpful (e.g., File A -> File B)."
        )
        return self.llm.generate(prompt)

    def analyze_dependencies(self, codebase_files: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Builds a dependency graph based on file paths and imports."""
        g = nx.DiGraph()
        
        # Create all nodes
        file_paths = [file["rel_path"] for file in codebase_files]
        for path in file_paths:
            g.add_node(path)
            
        # Add edges
        for file in codebase_files:
            source = file["rel_path"]
            imports = file.get("parsed_data", {}).get("imports", [])
            
            for imp in imports:
                # Resolve relative or module imports
                module_name = imp.get("module") or ""
                names = imp.get("names") or []
                
                # Check if import refers to another file in the codebase
                # E.g. "from backend.utils import helper" -> matches backend/utils.py
                import_candidates = []
                if module_name:
                    import_candidates.append(module_name.replace(".", "/") + ".py")
                    import_candidates.append(module_name.replace(".", "/") + "/__init__.py")
                for name in names:
                    import_candidates.append(name.replace(".", "/") + ".py")
                    
                for candidate in import_candidates:
                    # Clean candidate path
                    for f in file_paths:
                        if f.endswith(candidate) or candidate in f:
                            g.add_edge(source, f)
                            
        # Format for visualization / JSON output
        nodes = [{"id": node, "group": os.path.dirname(node) or "root"} for node in g.nodes]
        edges = [{"source": u, "target": v} for u, v in g.edges]
        
        return {"nodes": nodes, "links": edges}

    def categorize_architecture(self, codebase_files: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Categorizes repository files into architectural layers based on heuristics."""
        categories = {
            "Frontend": [],
            "Backend": [],
            "Database": [],
            "Authentication": [],
            "API Layer": [],
            "Services": [],
            "Utilities": []
        }
        
        for file in codebase_files:
            path = file["rel_path"].lower()
            content = file["content"].lower()
            
            # Simple heuristic classification
            is_frontend = (
                "streamlit" in content or "react" in content or "vue" in content or
                "html" in path or "css" in path or "js" in path and "frontend" in path or
                "ts" in path and "frontend" in path
            )
            is_auth = (
                "jwt" in content or "oauth" in content or "auth" in path or 
                "login" in content and "password" in content or "session" in content or
                "cryptography" in content or "passlib" in content
            )
            is_api = (
                "fastapi" in content or "router" in content or "blueprint" in content or
                "controller" in path or "endpoint" in path or "api" in path or
                "app.get" in content or "app.post" in content
            )
            is_db = (
                "sql" in content or "postgres" in content or "sqlite" in content or
                "database" in path or "db" in path or "models" in path or
                "prisma" in path or "sqlalchemy" in content or "mongodb" in content
            )
            is_utils = (
                "utils" in path or "helpers" in path or "utils" in content or
                "config" in path or "settings" in path
            )
            
            if is_auth:
                categories["Authentication"].append(file["rel_path"])
            elif is_frontend:
                categories["Frontend"].append(file["rel_path"])
            elif is_api:
                categories["API Layer"].append(file["rel_path"])
            elif is_db:
                categories["Database"].append(file["rel_path"])
            elif is_utils:
                categories["Utilities"].append(file["rel_path"])
            elif "service" in path or "services" in path:
                categories["Services"].append(file["rel_path"])
            else:
                categories["Backend"].append(file["rel_path"])
                
        return categories

    def generate_documentation(self, doc_type: str, codebase_files: List[Dict[str, Any]], categories: Dict[str, List[str]]) -> str:
        """Generates API, Function, or Project-level Documentation using codebase metadata."""
        # Collate summary metadata
        file_list = [f["rel_path"] for f in codebase_files]
        summary_str = f"Files: {', '.join(file_list[:15])}\n"
        for cat, paths in categories.items():
            if paths:
                summary_str += f"- {cat}: {', '.join(paths[:5])}\n"
                
        if doc_type == "api":
            # Find files in API layer or endpoint declarations
            api_files = categories.get("API Layer", []) or categories.get("Backend", [])
            api_code = ""
            for f in codebase_files:
                if f["rel_path"] in api_files[:3]:
                    api_code += f"File: {f['rel_path']}\nCode:\n{f['content'][:1500]}\n\n"
                    
            prompt = (
                f"You are a technical writer. Write a REST API Documentation for this repository based on the code below:\n\n"
                f"{api_code}\n"
                f"Format as Markdown. For each endpoint found, describe:\n"
                f"- Endpoint path and HTTP Method (e.g. GET /api/v1/users)\n"
                f"- Purpose of the endpoint\n"
                f"- Request parameters / body structure\n"
                f"- Expected response payload"
            )
            return self.llm.generate(prompt)
            
        elif doc_type == "function":
            # Extract up to 5 major functions
            func_code = ""
            count = 0
            for f in codebase_files:
                funcs = f.get("parsed_data", {}).get("functions", [])
                for fn in funcs[:2]:
                    if count >= 4:
                        break
                    func_code += f"File: {f['rel_path']}, Class: {fn.get('class_name') or 'None'}, Function: {fn['name']}\nCode:\n{fn['content']}\n\n"
                    count += 1
                    
            prompt = (
                f"You are an API technical writer. Generate a comprehensive Function Reference Documentation for the following major functions:\n\n"
                f"{func_code}\n"
                f"Format as Markdown. Include:\n"
                f"- Description of the function's task\n"
                f"- Input arguments (names, types, roles)\n"
                f"- Output / return values (types, structure)\n"
                f"- Internal or external dependencies"
            )
            return self.llm.generate(prompt)
            
        else: # project / system README
            prompt = (
                f"You are a principal engineer. Generate the Project Documentation for this codebase based on its files and layout:\n\n"
                f"{summary_str}\n"
                f"Include sections:\n"
                f"1. Project Overview & Scope\n"
                f"2. Architecture & Major Layers (Frontend, Backend, DB, API, Auth, Utilities)\n"
                f"3. File structure breakdown\n"
                f"4. Development setup instructions"
            )
            return self.llm.generate(prompt)

    def generate_repository_summary(self, codebase_files: List[Dict[str, Any]], categories: Dict[str, List[str]]) -> Dict[str, str]:
        """Generates High-level, Architecture, and Component Summaries, plus a Mermaid diagram, in a single LLM call."""
        file_list = [f["rel_path"] for f in codebase_files]
        categories_desc = "\n".join([f"- {cat}: {len(paths)} files" for cat, paths in categories.items() if paths])
        
        prompt = (
            f"You are a principal software architect. Analyze the following repository metadata and generate a structured project summary.\n"
            f"Files indexed: {len(file_list)}\n"
            f"Layout:\n{categories_desc}\n\n"
            f"Please generate four distinct outputs. Format the final response using these exact delimiter headers:\n\n"
            f"---HIGH_LEVEL---\n"
            f"Summarize the project's purpose, primary features, and technology stack (inferred from languages and libraries).\n\n"
            f"---ARCHITECTURE---\n"
            f"Describe the system architecture and connections between Frontend, Backend, API layer, Database, etc.\n\n"
            f"---COMPONENTS---\n"
            f"Describe the role of each directory/module in 1-2 sentences. Major files: {', '.join(file_list[:20])}\n\n"
            f"---DIAGRAM---\n"
            f"Generate a clean and accurate Mermaid.js graph definition representing the system architecture. Use TD (Top-Down) or LR (Left-to-Right). Output ONLY the raw diagram code, no markdown fences."
        )
        
        response = self.llm.generate(prompt)
        
        # Parse sections based on headers
        high_level = ""
        arch_summary = ""
        comp_summary = ""
        diagram = ""
        
        sections = re.split(r"---(?:HIGH_LEVEL|ARCHITECTURE|COMPONENTS|DIAGRAM)---", response)
        headers = re.findall(r"---(HIGH_LEVEL|ARCHITECTURE|COMPONENTS|DIAGRAM)---", response)
        
        content_idx = 1 if len(sections) > len(headers) else 0
        
        for i, header in enumerate(headers):
            if i + content_idx < len(sections):
                val = sections[i + content_idx].strip()
                if header == "HIGH_LEVEL":
                    high_level = val
                elif header == "ARCHITECTURE":
                    arch_summary = val
                elif header == "COMPONENTS":
                    comp_summary = val
                elif header == "DIAGRAM":
                    diagram = val
                    
        # Fallback if parsing failed
        if not high_level and not arch_summary and not comp_summary:
            high_level = response
            
        # Clean diagram markup
        if diagram:
            diagram = re.sub(r"```(mermaid)?\n", "", diagram)
            diagram = re.sub(r"\n```", "", diagram)
            diagram = diagram.strip()
            
        return {
            "high_level": high_level,
            "architecture": arch_summary,
            "components": comp_summary,
            "diagram": diagram
        }
