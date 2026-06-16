from typing import List, Dict, Any, Optional
import os

class HierarchicalChunker:
    """
    Chunks parsed source code into 4 hierarchical levels:
    - Level 1: File Chunk (contains file overview, imports, classes, and functions list)
    - Level 2: Class Chunk (enclosing class code block)
    - Level 3: Function Chunk (enclosing global function code block)
    - Level 4: Method Chunk (enclosing method code block within a class)
    """
    
    @staticmethod
    def generate_chunks(file_path: str, language: str, parsed_data: Dict[str, Any], content: str) -> List[Dict[str, Any]]:
        chunks = []
        rel_path = file_path # Keep relative or absolute path
        
        classes = parsed_data.get("classes", [])
        functions = parsed_data.get("functions", [])
        imports = parsed_data.get("imports", [])
        
        # 1. Level 1: File Summary Chunk
        import_summary = []
        for imp in imports:
            if "names" in imp:
                import_summary.extend(imp["names"])
            elif "content" in imp:
                import_summary.append(imp["content"].strip())
                
        class_names = [cls["name"] for cls in classes]
        # Only global functions, or all functions list for index
        func_names = [f["name"] for f in functions if not f.get("class_name")]
        method_names = [f["name"] for f in functions if f.get("class_name")]
        
        file_header = f"File: {rel_path} ({language})\n"
        structure_desc = f"Structure:\n"
        if import_summary:
            structure_desc += f"- Imports: {', '.join(import_summary[:10])}\n"
        if class_names:
            structure_desc += f"- Classes: {', '.join(class_names)}\n"
        if func_names:
            structure_desc += f"- Global Functions: {', '.join(func_names)}\n"
        if method_names:
            structure_desc += f"- Class Methods: {', '.join(method_names)}\n"
            
        file_content = file_header + structure_desc
        
        chunks.append({
            "chunk_id": f"{rel_path}::file",
            "chunk_type": "file",
            "file_path": rel_path,
            "language": language,
            "class_name": "",
            "function_name": "",
            "parent_class": "",
            "content": file_content,
            "summary": f"Structure and imports for {os.path.basename(file_path)}"
        })
        
        # 2. Level 2: Class Chunks
        for cls in classes:
            class_name = cls["name"]
            chunks.append({
                "chunk_id": f"{rel_path}::class::{class_name}",
                "chunk_type": "class",
                "file_path": rel_path,
                "language": language,
                "class_name": class_name,
                "function_name": "",
                "parent_class": "",
                "content": cls["content"],
                "summary": cls.get("docstring", "") or f"Class definition for {class_name}"
            })
            
        # 3. Level 3 & 4: Function and Method Chunks
        for func in functions:
            func_name = func["name"]
            parent_class = func.get("class_name") or ""
            
            if parent_class:
                # Level 4: Method
                chunks.append({
                    "chunk_id": f"{rel_path}::method::{parent_class}::{func_name}",
                    "chunk_type": "method",
                    "file_path": rel_path,
                    "language": language,
                    "class_name": parent_class,
                    "function_name": func_name,
                    "parent_class": parent_class,
                    "content": func["content"],
                    "summary": func.get("docstring", "") or f"Method {func_name} in class {parent_class}"
                })
            else:
                # Level 3: Function
                chunks.append({
                    "chunk_id": f"{rel_path}::function::{func_name}",
                    "chunk_type": "function",
                    "file_path": rel_path,
                    "language": language,
                    "class_name": "",
                    "function_name": func_name,
                    "parent_class": "",
                    "content": func["content"],
                    "summary": func.get("docstring", "") or f"Function definition for {func_name}"
                })
                
        return chunks
