"""AST constrained edit-location candidates for Python source files."""

import ast
import re


_NODE_ID_RE = re.compile(r"\bN\d+\b", re.IGNORECASE)


def _overlaps(start, end, intervals):
    if not intervals:
        return True
    return any(
        start <= interval_end and end >= interval_start
        for interval_start, interval_end in intervals
    )


def _source_segment(source, node):
    segment = ast.get_source_segment(source, node)
    if segment is None:
        lines = source.splitlines()
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start)
        segment = "\n".join(lines[start - 1 : end])
    return segment.strip()


def extract_edit_candidates(
    file_name, source, allowed_intervals=None, max_candidates=120
):
    """Extract stable, line-addressable statement candidates from a Python file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    candidates = []

    def visit(node, scope=()):
        current_scope = scope
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            current_scope = scope + (node.name,)

        if isinstance(node, ast.stmt) and not isinstance(
            node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", start)
            if start is not None and end is not None and _overlaps(
                start, end, allowed_intervals
            ):
                candidates.append(
                    {
                        "file": file_name,
                        "type": type(node).__name__,
                        "start_line": start,
                        "end_line": end,
                        "scope": ".".join(current_scope),
                        "code": _source_segment(source, node),
                    }
                )

        for child in ast.iter_child_nodes(node):
            visit(child, current_scope)

    visit(tree)
    candidates.sort(
        key=lambda item: (item["start_line"], item["end_line"], item["type"])
    )

    # Keep the prompt bounded while retaining the source order used by the model.
    if max_candidates and len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]
    return candidates


def assign_candidate_ids(candidates):
    """Assign deterministic IDs and return an ID lookup table."""
    by_id = {}
    for index, candidate in enumerate(candidates, start=1):
        candidate = dict(candidate)
        candidate["id"] = f"N{index:04d}"
        by_id[candidate["id"]] = candidate
        candidates[index - 1] = candidate
    return by_id


def format_candidate_prompt(candidates):
    """Format AST candidates for a constrained localization prompt."""
    grouped = []
    current_file = None
    for candidate in candidates:
        if candidate["file"] != current_file:
            current_file = candidate["file"]
            grouped.append(f"### File: {current_file}")
        span = f"{candidate['start_line']}-{candidate['end_line']}"
        scope = candidate["scope"] or "module"
        code = candidate["code"]
        if len(code) > 800:
            code = code[:797] + "..."
        grouped.append(
            f"[{candidate['id']}] {candidate['type']} lines {span} "
            f"scope={scope}\n{code}"
        )
    return "\n".join(grouped)


def parse_selected_nodes(raw_output, by_id, file_names):
    """Convert model-selected node IDs into Agentless line-location records."""
    selected = []
    seen = set()
    for raw_id in _NODE_ID_RE.findall(raw_output or ""):
        node_id = raw_id.upper()
        if node_id in by_id and node_id not in seen:
            selected.append(by_id[node_id])
            seen.add(node_id)

    result = {file_name: [""] for file_name in file_names}
    for candidate in selected:
        start = candidate["start_line"]
        end = candidate["end_line"]
        location = f"line: {start}" if start == end else f"line: {start}-{end}"
        result[candidate["file"]][0] = (
            f"{result[candidate['file']][0]}\n{location}"
        ).strip()
    return result
