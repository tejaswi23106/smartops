"""MCP server exposing the operational tables to agents through read-only Pandas tools.

Run standalone over stdio:  python -m smartops.data_server
Agents never send code: query_table takes a structured spec (filters, group-by, aggregations) that is
validated against the table's columns, so there is no eval(), no df.query() string and nothing that
can write. Tables are loaded once and every operation works on a copy.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

MAX_ROWS = 50
OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains"}
FUNCS = {"count", "sum", "mean", "median", "min", "max", "nunique", "share"}
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)


class QueryError(ValueError):
    pass


class DataStore:
    def __init__(self, tables_dir: Path):
        self._tables = {p.stem: pd.read_csv(p) for p in sorted(Path(tables_dir).glob("*.csv"))}

    def names(self) -> list[str]:
        return list(self._tables)

    def frame(self, table: str) -> pd.DataFrame:
        if table not in self._tables:
            raise QueryError(f"unknown table {table!r}; tables: {self.names()}")
        return self._tables[table].copy()  # callers can never touch the stored frame

    # ---- tool implementations -------------------------------------------------------------------
    def list_tables(self) -> dict:
        return {name: {"rows": len(df), "columns": list(df.columns)} for name, df in self._tables.items()}

    def describe_table(self, table: str) -> dict:
        df = self.frame(table)
        cols = {}
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                cols[c] = {"type": "boolean", "true": int(s.sum()), "false": int((~s).sum())}
            elif pd.api.types.is_numeric_dtype(s):
                cols[c] = {"type": "number", "min": _py(s.min()), "max": _py(s.max()),
                           "mean": round(float(s.mean()), 2)}
            else:
                vals = s.astype(str)
                top = vals.value_counts()
                cols[c] = {"type": "text", "distinct": int(vals.nunique()),
                           "values": list(top.index[:12]) if vals.nunique() <= 12 else list(top.index[:5])}
        return {"table": table, "rows": len(df), "columns": cols}

    def query_table(self, table: str, filters: list[dict] | None = None, group_by: list[str] | None = None,
                    aggregations: list[dict] | None = None, columns: list[str] | None = None,
                    sort_by: str | None = None, descending: bool = False, limit: int = 20) -> dict:
        df = self.frame(table)
        valid = set(df.columns)

        def check(col: str) -> str:
            if col not in valid:
                raise QueryError(f"unknown column {col!r} in {table}; columns: {sorted(valid)}")
            return col

        for f in filters or []:
            df = df[_mask(df, check(f["column"]), f.get("op", "=="), f.get("value"))]
        matched = len(df)

        if aggregations:
            group_by = [check(c) for c in group_by or []]
            out = {}
            for a in aggregations:
                func = a.get("func", "count")
                if func not in FUNCS:
                    raise QueryError(f"unknown func {func!r}; use one of {sorted(FUNCS)}")
                col = a.get("column", "*")
                name = a.get("as") or (f"{func}_{col}" if col != "*" else func)
                if func == "count":
                    series = df.assign(_one=1)["_one"]
                    out[name] = series.groupby([df[g] for g in group_by]).sum() if group_by else len(df)
                elif func == "share":  # fraction of rows matching a condition, e.g. failed deployments
                    hit = _mask(df, check(col), a.get("op", "=="), a.get("value")).astype(float)
                    val = hit.groupby([df[g] for g in group_by]).mean() if group_by else (hit.mean() if len(hit) else 0.0)
                    out[name] = val.round(4) if group_by else round(float(val), 4)
                else:
                    s = df[check(col)]
                    val = getattr(s.groupby([df[g] for g in group_by]), func)() if group_by else getattr(s, func)()
                    out[name] = val.round(2) if group_by else _py(val)
            if group_by:
                res = pd.DataFrame(out).reset_index()
            else:
                res = pd.DataFrame([out])
        else:
            res = df[[check(c) for c in columns]] if columns else df

        if sort_by:
            res = res.sort_values(check(sort_by) if sort_by in valid else sort_by, ascending=not descending)
        limit = max(1, min(int(limit), MAX_ROWS))
        rows = [{k: _py(v) for k, v in r.items()} for r in res.head(limit).to_dict("records")]
        return {"table": table, "matched_rows": matched, "returned_rows": len(rows),
                "truncated": len(res) > limit, "rows": rows}


def _mask(df: pd.DataFrame, col: str, op: str, value: Any) -> pd.Series:
    if op not in OPS:
        raise QueryError(f"unknown op {op!r}; use one of {sorted(OPS)}")
    s = df[col]
    if pd.api.types.is_bool_dtype(s) and isinstance(value, str):
        value = value.strip().lower() == "true"
    if op == "contains":
        return s.astype(str).str.contains(str(value), case=False, regex=False)
    if op in ("in", "not_in"):
        vals = value if isinstance(value, list) else [value]
        m = s.isin(vals)
        return m if op == "in" else ~m
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise QueryError(f"column {col!r} is numeric; got {value!r}") from None
    return {"==": s == value, "!=": s != value, ">": s > value, ">=": s >= value,
            "<": s < value, "<=": s <= value}[op]


def _py(v: Any) -> Any:
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return round(v, 4)
    return v


def build_server(tables_dir: Path | str | None = None) -> MCPServer:
    if tables_dir is None:
        tables_dir = os.environ.get("SMARTOPS_TABLES") or Path(__file__).resolve().parents[2] / "data" / "tables"
    store = DataStore(Path(tables_dir))
    server = MCPServer("smartops-data", instructions="Read-only access to Kestrel Cloud operational tables.")

    @server.tool(annotations=READ_ONLY)
    def list_tables() -> dict:
        """List the available tables with their row counts and column names."""
        return store.list_tables()

    @server.tool(annotations=READ_ONLY)
    def describe_table(table: str | None = None) -> dict:
        """Describe each column of a table: type, range or the distinct values it takes.
        Leave table out to describe every table."""
        if not table:
            return {"tables": [store.describe_table(t) for t in store.names()]}
        return _safe(store.describe_table, table)

    @server.tool(annotations=READ_ONLY)
    def query_table(table: str | None = None, filters: list[dict] | None = None, group_by: list[str] | None = None,
                    aggregations: list[dict] | None = None, columns: list[str] | None = None,
                    sort_by: str | None = None, descending: bool = False, limit: int = 20) -> dict:
        """Read rows or aggregates from a table. No code is accepted.
        filters: [{"column": "severity", "op": "==", "value": "SEV1"}]; ops: == != > >= < <= in not_in contains.
        group_by: ["team"]. aggregations: [{"column": "time_to_ack_min", "func": "mean"}]; funcs: count
        (column "*"), sum, mean, median, min, max, nunique, share (fraction of rows where column op value,
        e.g. {"column": "outcome", "func": "share", "op": "in", "value": ["failed", "rolled_back"]}).
        Without aggregations, returns matching rows (pick fields with columns). At most 50 rows.
        table is required."""
        # table is optional in the schema on purpose: a call that forgets it gets a readable error the
        # agent can fix, instead of the whole request being rejected by the LLM provider.
        if not table:
            return {"error": f"table is required; tables: {store.names()}"}
        return _safe(store.query_table, table, filters, group_by, aggregations, columns, sort_by, descending, limit)

    return server


def _safe(fn, *args) -> dict:
    try:
        return fn(*args)
    except (QueryError, KeyError, TypeError) as e:
        return {"error": str(e)}


if __name__ == "__main__":
    build_server().run()
