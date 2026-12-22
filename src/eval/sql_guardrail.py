"""Strict read-only SQLite guardrail to prevent SQL injection and destructive statements."""

from __future__ import annotations

import re
from dataclasses import dataclass

try:
    import sqlglot
    from sqlglot import exp

    _HAS_SQLGLOT = True
except ImportError:  # pragma: no cover - optional fallback for lean dev environments
    _HAS_SQLGLOT = False

FORBIDDEN_KEYWORDS = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "GRANT",
        "REVOKE",
        "LOAD_EXTENSION",
        "EXEC",
        "EXECUTE",
    }
)

FORBIDDEN_FUNCTIONS = frozenset({"LOAD_EXTENSION"})

_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_FUNC_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GuardrailResult:
    """Result of checking a generated SQL query."""

    is_safe: bool
    sql: str
    reason: str = "ok"


def extract_sql(raw_output: str) -> tuple[str, bool]:
    """Extract SQL from model output.

    Returns ``(sql, has_strict_tag)`` where ``has_strict_tag`` is ``True`` only when
    the output strictly contains a single ``<sql>...</sql>`` block with no extraneous prose.
    """
    if not raw_output:
        return "", False

    stripped = raw_output.strip()
    tag_match = _SQL_TAG_RE.search(stripped)
    if tag_match:
        sql = tag_match.group(1).strip()
        is_strict = stripped.lower().startswith("<sql>") and stripped.lower().endswith("</sql>")
        # Reject multiple <sql> blocks as non-strict
        if len(_SQL_TAG_RE.findall(stripped)) != 1:
            is_strict = False
        return sql, is_strict

    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match:
        return fence_match.group(1).strip(), False

    return stripped, False


def _strip_comments(sql: str) -> str:
    """Strip SQL comments without modifying string literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if not in_double and ch == "'":
            if in_single and nxt == "'":
                out.append("''")
                i += 2
                continue
            in_single = not in_single
            out.append(ch)
            i += 1
            continue

        if not in_single and ch == '"':
            if in_double and nxt == '"':
                out.append('""')
                i += 2
                continue
            in_double = not in_double
            out.append(ch)
            i += 1
            continue

        if not in_single and not in_double:
            if ch == "-" and nxt == "-":
                while i < n and sql[i] != "\n":
                    i += 1
                continue
            if ch == "/" and nxt == "*":
                end = sql.find("*/", i + 2)
                if end == -1:
                    return ""  # Unterminated block comment -> reject
                i = end + 2
                out.append(" ")
                continue

        out.append(ch)
        i += 1
    return "".join(out)


def _split_statements(sql: str) -> list[str]:
    """Split SQL on semicolons outside string literals."""
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if not in_double and ch == "'":
            if in_single and nxt == "'":
                buf.append("''")
                i += 2
                continue
            in_single = not in_single
            buf.append(ch)
        elif not in_single and ch == '"':
            if in_double and nxt == '"':
                buf.append('""')
                i += 2
                continue
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double and ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def validate_sql(sql: str) -> GuardrailResult:
    """Validate that ``sql`` is a single, read-only SQLite ``SELECT``/``WITH``/``UNION`` query."""
    if not sql or not sql.strip():
        return GuardrailResult(is_safe=False, sql="", reason="empty_sql")

    raw_stripped = sql.strip()
    unquoted_raw = _STRING_LITERAL_RE.sub("", raw_stripped)
    # Reject explicit SQL comment tokens in untrusted outputs (common injection vector)
    if "--" in unquoted_raw or "/*" in unquoted_raw or "*/" in unquoted_raw:
        return GuardrailResult(is_safe=False, sql="", reason="sql_comment_disallowed")

    cleaned = _strip_comments(raw_stripped).strip()
    if not cleaned:
        return GuardrailResult(is_safe=False, sql="", reason="empty_or_malformed_comment")

    statements = _split_statements(cleaned)
    if len(statements) != 1:
        return GuardrailResult(is_safe=False, sql="", reason="multiple_statements_disallowed")

    stmt = statements[0].strip()

    # Token scan outside string literals
    unquoted = _STRING_LITERAL_RE.sub(" ", stmt)
    words = [w.upper() for w in _WORD_RE.findall(unquoted)]
    if not words:
        return GuardrailResult(is_safe=False, sql="", reason="no_sql_tokens")

    if words[0] not in {"SELECT", "WITH"}:
        return GuardrailResult(is_safe=False, sql="", reason=f"disallowed_statement_start:{words[0]}")

    for fn in _FUNC_CALL_RE.findall(unquoted):
        if fn.upper() in FORBIDDEN_FUNCTIONS:
            return GuardrailResult(is_safe=False, sql="", reason=f"forbidden_keyword:{fn.upper()}")

    # AST verification via sqlglot (preferred — avoids false positives on column names like `update`)
    if _HAS_SQLGLOT:
        try:
            parsed = sqlglot.parse(stmt, read="sqlite")
        except (sqlglot.errors.SqlglotError, IndexError) as exc:
            return GuardrailResult(is_safe=False, sql="", reason=f"parse_error:{exc}")
        if len(parsed) != 1 or parsed[0] is None:
            return GuardrailResult(is_safe=False, sql="", reason="invalid_ast_count")
        root = parsed[0]
        if not isinstance(root, (exp.Select, exp.Union, exp.Subquery)):
            return GuardrailResult(is_safe=False, sql="", reason=f"disallowed_ast:{type(root).__name__}")
        forbidden_nodes = tuple(
            node_cls
            for node_cls in (
                getattr(exp, "Insert", None),
                getattr(exp, "Update", None),
                getattr(exp, "Delete", None),
                getattr(exp, "Drop", None),
                getattr(exp, "Create", None),
                getattr(exp, "Alter", None),
                getattr(exp, "Command", None),
                getattr(exp, "Pragma", None),
                getattr(exp, "Attach", None),
                getattr(exp, "Detach", None),
                getattr(exp, "Transaction", None),
                getattr(exp, "Commit", None),
                getattr(exp, "Rollback", None),
            )
            if node_cls is not None
        )
        if any(isinstance(node, forbidden_nodes) for node in root.walk()):
            return GuardrailResult(is_safe=False, sql="", reason="forbidden_ast_node")
        # Catch SQLite-specific DDL/DML keywords inside CTEs or weird parses
        for word in words:
            if word in {"ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "LOAD_EXTENSION"}:
                return GuardrailResult(is_safe=False, sql="", reason=f"forbidden_keyword:{word}")
    else:
        # Strict fallback when sqlglot is not installed
        for word in words:
            if word in FORBIDDEN_KEYWORDS:
                return GuardrailResult(is_safe=False, sql="", reason=f"forbidden_keyword:{word}")

    return GuardrailResult(is_safe=True, sql=f"{stmt};", reason="ok")
