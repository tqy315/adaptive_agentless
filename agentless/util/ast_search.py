"""AST-based symbol search used by the structure-guided Agentless variant."""

import ast
import re


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tokens(value):
    tokens = set()
    for token in _TOKEN_RE.findall(value or ""):
        token = token.lower()
        tokens.add(token)
        tokens.update(part for part in token.split("_") if part)
    return tokens


def _node_text(node, lines):
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start)
    return "\n".join(lines[start - 1 : end])


def _symbol(kind, name, node, qualified_name, lines, docstring=""):
    return {
        "kind": kind,
        "name": name,
        "qualified_name": qualified_name,
        "start_line": getattr(node, "lineno", 1),
        "end_line": getattr(node, "end_lineno", getattr(node, "lineno", 1)),
        "text": _node_text(node, lines),
        "docstring": docstring or "",
    }


class _SymbolVisitor(ast.NodeVisitor):
    def __init__(self, lines):
        self.lines = lines
        self.parents = []
        self.symbols = []

    def _qualified_name(self, name):
        return ".".join(self.parents + [name])

    def visit_ClassDef(self, node):
        name = self._qualified_name(node.name)
        self.symbols.append(
            _symbol(
                "class",
                node.name,
                node,
                name,
                self.lines,
                ast.get_docstring(node),
            )
        )
        self.parents.append(node.name)
        self.generic_visit(node)
        self.parents.pop()

    def visit_FunctionDef(self, node):
        name = self._qualified_name(node.name)
        self.symbols.append(
            _symbol(
                "method" if self.parents else "function",
                node.name,
                node,
                name,
                self.lines,
                ast.get_docstring(node),
            )
        )
        self.parents.append(node.name)
        self.generic_visit(node)
        self.parents.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node):
        for target in node.targets:
            if isinstance(target, ast.Name):
                name = self._qualified_name(target.id)
                self.symbols.append(
                    _symbol("variable", target.id, node, name, self.lines)
                )
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name):
            name = self._qualified_name(node.target.id)
            self.symbols.append(
                _symbol("variable", node.target.id, node, name, self.lines)
            )
        self.generic_visit(node)


def extract_symbols(file_name, source):
    """Return AST symbols with stable source line spans for one Python file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines = source.splitlines()
    visitor = _SymbolVisitor(lines)
    visitor.visit(tree)
    for symbol in visitor.symbols:
        symbol["file"] = file_name
    return visitor.symbols


def rank_symbols(problem_statement, file_contents, limit=40):
    """Rank symbols by lexical overlap with the issue and return AST context."""
    issue_tokens = _tokens(problem_statement)
    ranked = []
    for file_name, source in file_contents.items():
        path_tokens = _tokens(file_name)
        for symbol in extract_symbols(file_name, source):
            symbol_tokens = _tokens(
                " ".join(
                    [
                        file_name,
                        symbol["name"],
                        symbol["qualified_name"],
                        symbol["docstring"],
                        symbol["text"][:1200],
                    ]
                )
            )
            overlap = issue_tokens & symbol_tokens
            path_overlap = issue_tokens & path_tokens
            score = 3 * len(overlap) + len(path_overlap)
            if symbol["name"].lower() in issue_tokens:
                score += 8
            ranked.append((score, symbol))

    ranked.sort(key=lambda item: (-item[0], item[1]["file"], item[1]["start_line"]))
    lines = []
    for score, symbol in ranked[:limit]:
        matches = sorted(_tokens(symbol["name"]) & issue_tokens)
        match_text = ", ".join(matches) if matches else "none"
        lines.append(
            f"- {symbol['file']} :: {symbol['kind']} "
            f"{symbol['qualified_name']} "
            f"(lines {symbol['start_line']}-{symbol['end_line']}; "
            f"matched: {match_text}; score: {score})"
        )
    return "\n".join(lines)


def build_ast_context(problem_statement, file_contents, limit=40):
    context = rank_symbols(problem_statement, file_contents, limit=limit)
    if not context:
        return ""
    return (
        "### AST SYMBOL INDEX ###\n"
        "The following symbols were extracted from the candidate files. "
        "Use their names and line spans to focus localization and edits.\n"
        f"{context}"
    )
