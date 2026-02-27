"""
Agentic Search Demo — Claude Code style
Gives Claude filesystem tools and lets it drive its own codebase exploration.

Usage:
    pip install anthropic
    python agentic_search.py
"""

import os
import json
import fnmatch
import anthropic

# ── Config ────────────────────────────────────────────────────────────────────
ROOT_DIR   = "."          # directory to search (change to your repo path)
MAX_TURNS  = 10           # safety cap on agentic loop iterations
MODEL      = "claude-opus-4-6"

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

# ── Tool implementations ──────────────────────────────────────────────────────

def list_directory(path: str = ".", max_depth: int = 2) -> dict:
    """Recursively list directory up to max_depth."""
    abs_path = os.path.join(ROOT_DIR, path.lstrip("/"))
    if not os.path.exists(abs_path):
        return {"error": f"Path not found: {path}"}

    result = []
    depth_base = abs_path.rstrip(os.sep).count(os.sep)

    for dirpath, dirnames, filenames in os.walk(abs_path):
        # skip hidden dirs and common noise
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".git")]
        depth = dirpath.count(os.sep) - depth_base
        if depth > max_depth:
            break
        indent = "  " * depth
        result.append(f"{indent}{os.path.basename(dirpath)}/")
        for f in sorted(filenames):
            result.append(f"{indent}  {f}")

    return {"tree": "\n".join(result), "path": path}


def read_file(path: str, start_line: int = 1, end_line: int = None) -> dict:
    """Read a file, optionally slicing to a line range."""
    abs_path = os.path.join(ROOT_DIR, path.lstrip("/"))
    if not os.path.exists(abs_path):
        return {"error": f"File not found: {path}"}
    if os.path.getsize(abs_path) > 200_000:
        return {"error": "File too large (>200KB). Use grep or specify line range."}

    with open(abs_path, "r", errors="replace") as f:
        lines = f.readlines()

    end_line = end_line or len(lines)
    sliced = lines[start_line - 1: end_line]
    numbered = [f"{start_line + i:4d} | {l}" for i, l in enumerate(sliced)]
    return {
        "path": path,
        "total_lines": len(lines),
        "shown_lines": f"{start_line}-{end_line}",
        "content": "".join(numbered)
    }


def grep_search(pattern: str, path: str = ".", file_glob: str = "*",
                ignore_case: bool = True, max_results: int = 30) -> dict:
    """Search for a regex/string pattern across files."""
    import re
    abs_root = os.path.join(ROOT_DIR, path.lstrip("/"))
    flags = re.IGNORECASE if ignore_case else 0
    matches = []

    for dirpath, dirnames, filenames in os.walk(abs_root):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".git")]
        for fname in filenames:
            if not fnmatch.fnmatch(fname, file_glob):
                continue
            fpath = os.path.join(dirpath, fname)
            rel   = os.path.relpath(fpath, ROOT_DIR)
            try:
                with open(fpath, "r", errors="replace") as f:
                    for i, line in enumerate(f, 1):
                        if re.search(pattern, line, flags):
                            matches.append({"file": rel, "line": i, "text": line.rstrip()})
                            if len(matches) >= max_results:
                                return {"matches": matches, "truncated": True}
            except Exception:
                pass

    return {"matches": matches, "count": len(matches), "truncated": False}


def get_file_summary(path: str) -> dict:
    """Return top-level structure of a Python file: classes, functions, imports."""
    import ast
    abs_path = os.path.join(ROOT_DIR, path.lstrip("/"))
    try:
        with open(abs_path, "r", errors="replace") as f:
            src = f.read()
        tree = ast.parse(src)
    except Exception as e:
        return {"error": str(e)}

    items = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            items.append({"type": type(node).__name__, "name": node.name, "line": node.lineno})
    imports = [ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    return {"path": path, "symbols": items[:40], "import_count": len(imports)}


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "list_directory",
        "description": "List directory tree up to max_depth. Use to explore project structure.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":      {"type": "string", "description": "Relative path to list", "default": "."},
                "max_depth": {"type": "integer", "description": "Max depth (1-4)", "default": 2}
            }
        }
    },
    {
        "name": "read_file",
        "description": "Read a file's contents, with optional line range.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":       {"type": "string", "description": "Relative file path"},
                "start_line": {"type": "integer", "default": 1},
                "end_line":   {"type": "integer", "description": "Optional last line to read"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "grep_search",
        "description": "Search for a pattern across files. Returns matching lines with file and line number.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern":     {"type": "string", "description": "Regex or string to search"},
                "path":        {"type": "string", "default": ".", "description": "Directory to search in"},
                "file_glob":   {"type": "string", "default": "*", "description": "File name filter e.g. '*.py'"},
                "ignore_case": {"type": "boolean", "default": True},
                "max_results": {"type": "integer", "default": 30}
            },
            "required": ["pattern"]
        }
    },
    {
        "name": "get_file_summary",
        "description": "Get classes, functions, and import count from a Python file without reading all content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to Python file"}
            },
            "required": ["path"]
        }
    }
]

TOOL_FNS = {
    "list_directory":  list_directory,
    "read_file":       read_file,
    "grep_search":     grep_search,
    "get_file_summary": get_file_summary,
}


# ── Agentic loop ──────────────────────────────────────────────────────────────

def run_agentic_search(user_query: str) -> str:
    """
    Core agentic loop:
      1. Send query + tools to Claude
      2. If Claude calls a tool → execute it, append result, repeat
      3. If Claude returns text with no tool call → done
    """
    system = (
        "You are a code exploration agent. Use the provided tools to explore the codebase "
        "and answer the user's question accurately. Think step by step: first understand the "
        "project structure, then find relevant files, then read the specific parts you need. "
        "Be efficient — don't read files you don't need."
    )
    messages = [{"role": "user", "content": user_query}]

    for turn in range(MAX_TURNS):
        print(f"\n{'─'*50}")
        print(f"[Turn {turn+1}] Calling Claude...")

        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=messages,
        )

        # Collect text + tool use blocks
        tool_calls = [b for b in response.content if b.type == "tool_use"]
        text_blocks = [b for b in response.content if b.type == "text"]

        if text_blocks:
            for t in text_blocks:
                print(f"[Claude] {t.text[:300]}{'...' if len(t.text) > 300 else ''}")

        # If no tool calls → final answer
        if response.stop_reason == "end_turn" or not tool_calls:
            final = " ".join(b.text for b in text_blocks if b.type == "text")
            return final

        # Append Claude's response to message history
        messages.append({"role": "assistant", "content": response.content})

        # Execute each tool call and collect results
        tool_results = []
        for call in tool_calls:
            fn   = TOOL_FNS.get(call.name)
            args = call.input
            print(f"[Tool] {call.name}({json.dumps(args, ensure_ascii=False)[:120]})")

            if fn:
                result = fn(**args)
            else:
                result = {"error": f"Unknown tool: {call.name}"}

            preview = json.dumps(result)[:200]
            print(f"  → {preview}{'...' if len(json.dumps(result)) > 200 else ''}")

            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": call.id,
                "content":     json.dumps(result)
            })

        # Feed tool results back as user turn
        messages.append({"role": "user", "content": tool_results})

    return "Max turns reached without a final answer."


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    queries = [
        "What does this project do? Give me a brief overview based on its structure and main files.",
        # "Where is authentication handled? Show me the relevant function.",
        # "What database models are defined and what are their fields?",
    ]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {q}")
        print('='*60)
        answer = run_agentic_search(q)
        print(f"\n{'='*60}")
        print(f"FINAL ANSWER:\n{answer}")