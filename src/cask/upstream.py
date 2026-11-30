"""Load functions from pinned third-party files without importing those modules.

TAA-k modules import HTTP clients at import time. DynamicRAG inference.py
imports vLLM and parses argv at import time. Compiling the named function or
class keeps those side effects out of this process.
"""

from __future__ import annotations

import ast
from pathlib import Path

from cask.paths import repo_root


PINS = {
    "taa-k": repo_root() / "third_party" / "taa-k",
    "dynamicrag": repo_root() / "third_party" / "DynamicRAG" / "inference.py",
    "ab-rag": repo_root() / "third_party" / "checkouts" / "ab-rag",
}


def load_function(path: Path, name: str, namespace: dict):
    if not path.is_file():
        raise FileNotFoundError(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(nodes) != 1:
        raise ValueError(f"{path} does not define exactly one function {name}")
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def load_class(path: Path, name: str, namespace: dict, constants: tuple[str, ...]):
    """Compile one class plus the assignment statements its defaults name."""
    if not path.is_file():
        raise FileNotFoundError(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            ids = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(item in constants for item in ids):
                body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == name:
            body.append(node)
    if not any(isinstance(node, ast.ClassDef) for node in body):
        raise ValueError(f"{path} does not define class {name}")
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]
