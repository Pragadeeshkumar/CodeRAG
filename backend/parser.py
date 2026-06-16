import ast
import re
from typing import List, Dict, Any, Optional

try:
    from tree_sitter_language_pack import get_parser
    HAS_TREE_SITTER = True
except ImportError:
    HAS_TREE_SITTER = False

class PythonASTParser:
    """Uses Python's built-in AST module to parse Python files."""
    def __init__(self, code: str):
        self.code = code
        self.code_lines = code.splitlines(keepends=True)
        self.classes = []
        self.functions = []
        self.imports = []
        self.current_class = None

    class Visitor(ast.NodeVisitor):
        def __init__(self, parser_instance):
            self.parser = parser_instance

        def visit_Import(self, node):
            names = [alias.name for alias in node.names]
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            content = "".join(self.parser.code_lines[start-1:end])
            self.parser.imports.append({
                "names": names,
                "start_line": start,
                "end_line": end,
                "content": content
            })
            self.generic_visit(node)

        def visit_ImportFrom(self, node):
            names = [alias.name for alias in node.names]
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            content = "".join(self.parser.code_lines[start-1:end])
            self.parser.imports.append({
                "module": node.module,
                "names": names,
                "start_line": start,
                "end_line": end,
                "content": content
            })
            self.generic_visit(node)

        def visit_ClassDef(self, node):
            prev_class = self.parser.current_class
            self.parser.current_class = node.name
            
            docstring = ast.get_docstring(node)
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            content = "".join(self.parser.code_lines[start-1:end])
            
            self.parser.classes.append({
                "name": node.name,
                "docstring": docstring or "",
                "start_line": start,
                "end_line": end,
                "content": content
            })
            
            self.generic_visit(node)
            self.parser.current_class = prev_class

        def visit_FunctionDef(self, node):
            self.visit_func(node)

        def visit_AsyncFunctionDef(self, node):
            self.visit_func(node)

        def visit_func(self, node):
            docstring = ast.get_docstring(node)
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            content = "".join(self.parser.code_lines[start-1:end])
            
            self.parser.functions.append({
                "name": node.name,
                "class_name": self.parser.current_class,
                "docstring": docstring or "",
                "start_line": start,
                "end_line": end,
                "content": content
            })
            self.generic_visit(node)

    def parse(self) -> Dict[str, Any]:
        try:
            tree = ast.parse(self.code)
            visitor = self.Visitor(self)
            visitor.visit(tree)
        except Exception as e:
            # Fallback to regex parser if AST parsing fails (e.g. invalid syntax)
            return RegexFallbackParser(self.code, "python").parse()

        return {
            "classes": self.classes,
            "functions": self.functions,
            "imports": self.imports
        }

class RegexFallbackParser:
    """Fallback parser using regular expressions for quick block extraction."""
    def __init__(self, code: str, language: str):
        self.code = code
        self.language = language
        self.lines = code.splitlines()

    def parse(self) -> Dict[str, Any]:
        classes = []
        functions = []
        imports = []
        
        # Super simplified regex matching for fallback
        # Match class keywords
        class_regex = re.compile(r'^\s*(class|struct|interface)\s+([a-zA-Z0-9_]+)')
        # Match function/method keywords
        func_regex = re.compile(r'^\s*(def|function|func|void|int|double|public|private|static)\s+([a-zA-Z0-9_]+)\s*\(')
        # Match imports
        import_regex = re.compile(r'^\s*(import|from|require|include|package)\s+')

        for idx, line in enumerate(self.lines):
            line_no = idx + 1
            
            # Match imports
            if import_regex.match(line):
                imports.append({
                    "start_line": line_no,
                    "end_line": line_no,
                    "content": line
                })
                continue

            # Match class
            class_match = class_regex.match(line)
            if class_match:
                name = class_match.group(2)
                # Read next 15 lines as approximate content
                end_line = min(line_no + 15, len(self.lines))
                content = "\n".join(self.lines[line_no-1:end_line])
                classes.append({
                    "name": name,
                    "docstring": "",
                    "start_line": line_no,
                    "end_line": end_line,
                    "content": content
                })
                continue

            # Match function
            func_match = func_regex.match(line)
            if func_match:
                name = func_match.group(2)
                if name in ("class", "struct", "interface", "if", "for", "while", "switch"):
                    continue
                end_line = min(line_no + 10, len(self.lines))
                content = "\n".join(self.lines[line_no-1:end_line])
                functions.append({
                    "name": name,
                    "class_name": None,
                    "docstring": "",
                    "start_line": line_no,
                    "end_line": end_line,
                    "content": content
                })

        return {
            "classes": classes,
            "functions": functions,
            "imports": imports
        }

class TreeSitterParser:
    """Parser using Tree-Sitter for languages like Java, JS, TS, C++, C, Go."""
    def __init__(self, code: str, language: str):
        self.code = code
        self.language = language
        self.code_bytes = code.encode("utf-8")
        self.code_lines = code.splitlines(keepends=True)
        self.classes = []
        self.functions = []
        self.imports = []

    def _find_identifier(self, node) -> str:
        """Finds the name of the function or class by traversing children."""
        for i in range(node.child_count()):
            child = node.child(i)
            if child.kind() in ("identifier", "type_identifier", "field_identifier", "property_identifier"):
                return self.code_bytes[child.start_byte():child.end_byte()].decode("utf-8", errors="ignore")
        return ""

    def _traverse(self, node, current_class: Optional[str] = None):
        node_type = node.kind()
        
        # Check for class-like definitions
        is_class = node_type in (
            "class_declaration", "class_definition", "class_specifier", 
            "struct_specifier", "interface_declaration", "enum_declaration"
        )
        
        # Check for function/method definitions
        is_func = node_type in (
            "function_definition", "function_declaration", 
            "method_definition", "method_declaration", "generator_declaration"
        )
        
        # Check for imports
        is_import = node_type in (
            "import_statement", "import_from_statement", "import_declaration", "package_declaration"
        )

        name = ""
        if is_class or is_func:
            name = self._find_identifier(node)

        start_line = node.start_position().row + 1
        end_line = node.end_position().row + 1
        content = "".join(self.code_lines[start_line-1:end_line])

        if is_class and name:
            self.classes.append({
                "name": name,
                "docstring": "",
                "start_line": start_line,
                "end_line": end_line,
                "content": content
            })
            # Traverse children with this class as parent
            for i in range(node.child_count()):
                self._traverse(node.child(i), current_class=name)
            return

        elif is_func and name:
            self.functions.append({
                "name": name,
                "class_name": current_class,
                "docstring": "",
                "start_line": start_line,
                "end_line": end_line,
                "content": content
            })
            # No need to traverse deep inside the function for other definitions
            return

        elif is_import:
            self.imports.append({
                "start_line": start_line,
                "end_line": end_line,
                "content": content
            })
            return

        # Default traversal
        for i in range(node.child_count()):
            self._traverse(node.child(i), current_class)

    def parse(self) -> Dict[str, Any]:
        if not HAS_TREE_SITTER:
            # Fallback to regex parser
            return RegexFallbackParser(self.code, self.language).parse()
        
        try:
            # Load the parser from tree-sitter-language-pack
            # Map standard language name to tree-sitter keys if necessary
            lang_key = self.language
            if lang_key == "typescript":
                lang_key = "tsx" # TSX works for TS too
            
            parser = get_parser(lang_key)
            tree = parser.parse(self.code)
            self._traverse(tree.root_node())
        except Exception as e:
            print(f"Tree-sitter parse failed: {e}. Falling back to Regex Parser.")
            return RegexFallbackParser(self.code, self.language).parse()

        return {
            "classes": self.classes,
            "functions": self.functions,
            "imports": self.imports
        }

def parse_code(code: str, language: str) -> Dict[str, Any]:
    """Main parsing entry point that routes to correct parser."""
    if language == "python":
        return PythonASTParser(code).parse()
    else:
        return TreeSitterParser(code, language).parse()
