import os
import shutil
import zipfile
import subprocess
from pathlib import Path
from typing import List, Dict, Any

IGNORE_DIRS = {
    ".git", "venv", ".venv", "node_modules", "__pycache__",
    "dist", "build", "target", ".idea", ".vscode", "bin", "obj"
}

SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".c": "c",
    ".go": "go"
}

def clean_dir(path: str) -> None:
    """Removes a directory if it exists."""
    if os.path.exists(path):
        shutil.rmtree(path)

def clone_github_repo(repo_url: str, dest_dir: str) -> str:
    """Clones a GitHub repository to the destination directory."""
    clean_dir(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    try:
        # Run git clone command
        result = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, dest_dir],
            capture_output=True,
            text=True,
            check=True
        )
        return dest_dir
    except subprocess.CalledProcessError as e:
        raise Exception(f"Failed to clone repository: {e.stderr}")

def extract_zip(zip_path: str, dest_dir: str) -> str:
    """Extracts a ZIP archive to the destination directory."""
    clean_dir(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(dest_dir)
    return dest_dir

def scan_repository(repo_path: str) -> List[Dict[str, Any]]:
    """
    Scans a repository path recursively and returns a list of dictionaries
    containing file path, relative file path, language, and raw content.
    """
    files_data = []
    base_path = Path(repo_path)
    
    for root, dirs, files in os.walk(repo_path):
        # In-place modify dirs to skip ignored directories
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        
        for file in files:
            file_path = Path(root) / file
            ext = file_path.suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                rel_path = file_path.relative_to(base_path)
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    
                    files_data.append({
                        "file_path": str(file_path.as_posix()),
                        "rel_path": str(rel_path.as_posix()),
                        "language": SUPPORTED_EXTENSIONS[ext],
                        "content": content
                    })
                except Exception as e:
                    print(f"Skipping file {file_path} due to read error: {e}")
                    
    return files_data
