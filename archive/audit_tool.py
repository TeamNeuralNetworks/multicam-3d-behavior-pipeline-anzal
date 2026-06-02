import os
import ast
from pathlib import Path

def get_script_info(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        tree = ast.parse(content)
        docstring = ast.get_docstring(tree)
        imports = [node.names[0].name for node in ast.walk(tree) if isinstance(node, ast.Import)]
        import_froms = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
        return docstring, list(set(imports + import_froms))
    except Exception as e:
        return f"Error: {e}", []

files = [f for f in os.listdir('.') if f.endswith('.py')] + [os.path.join('scripts', f) for f in os.listdir('scripts') if f.endswith('.py')]

for f in sorted(files):
    doc, imports = get_script_info(f)
    print(f"--- {f} ---")
    if doc:
        print(f"Doc: {doc.splitlines()[0][:100]}")
    print(f"Imports: {imports[:5]}")
