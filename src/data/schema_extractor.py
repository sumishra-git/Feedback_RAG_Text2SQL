"""
Schema Extractor (feeds Section 3.4 "Data Preprocessing" and 3.5 "Schema Embedding").

Reads a BIRD SQLite database file and produces one structured record per
table: table name, columns, data types, primary keys, foreign keys, table
relationships and a handful of representative sample values. This is the
raw material later converted into embeddings by SchemaEmbedder.

No external services are required — this module only touches the local
SQLite file, so it can be developed and tested before any API key exists.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

_PLAIN_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RESERVED_WORDS = {
    "add", "all", "alter", "and", "as", "between", "by", "case", "check", "column",
    "constraint", "create", "cross", "default", "delete", "distinct", "drop", "else",
    "end", "except", "exists", "from", "full", "group", "having", "in", "index", "inner",
    "insert", "intersect", "into", "is", "join", "key", "left", "like", "limit", "not",
    "null", "on", "or", "order", "outer", "primary", "references", "right", "select",
    "set", "table", "then", "to", "transaction", "union", "unique", "update", "using",
    "values", "when", "where", "with",
}


def quote_identifier(name: str) -> str:
    """Backtick-quote names SQLite cannot parse bare (spaces, hyphens, keywords)."""
    if _PLAIN_IDENTIFIER.fullmatch(name) and name.lower() not in _RESERVED_WORDS:
        return name
    return "`" + name.replace("`", "``") + "`"


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    is_primary_key: bool
    sample_values: list[str] = field(default_factory=list)


@dataclass
class ForeignKeyInfo:
    from_column: str
    to_table: str
    to_column: str


@dataclass
class TableSchema:
    table_name: str
    database_name: str
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKeyInfo]

    def to_text(self) -> str:
        """
        Render the table as a single text block. This is what gets embedded
        by SchemaEmbedder and what gets inserted into the SQL-generation
        prompt after linking — one canonical representation used throughout
        the pipeline.
        """
        col_lines = []
        for c in self.columns:
            pk_flag = " [PK]" if c.is_primary_key else ""
            samples = f" e.g. {', '.join(c.sample_values)}" if c.sample_values else ""
            col_lines.append(f"  - {quote_identifier(c.name)} ({c.data_type}){pk_flag}{samples}")

        fk_lines = [
            f"  - {quote_identifier(fk.from_column)} -> "
            f"{quote_identifier(fk.to_table)}"
            f"{'.' + quote_identifier(fk.to_column) if fk.to_column else ''}"
            for fk in self.foreign_keys
        ]

        parts = [f"Table: {quote_identifier(self.table_name)}", "Columns:", *col_lines]
        if fk_lines:
            parts += ["Foreign Keys:", *fk_lines]
        return "\n".join(parts)


class SchemaExtractor:
    """Extracts TableSchema objects for every table in a BIRD SQLite database."""

    def __init__(self, sample_values_per_column: int = 3):
        self.sample_values_per_column = sample_values_per_column

    def extract(self, sqlite_path: Path, database_name: str) -> list[TableSchema]:
        conn = sqlite3.connect(str(sqlite_path))
        conn.row_factory = sqlite3.Row
        try:
            table_names = self._list_tables(conn)
            return [
                self._extract_table(conn, database_name, t) for t in table_names
            ]
        finally:
            conn.close()

    # -- internal helpers -----------------------------------------------------

    def _list_tables(self, conn: sqlite3.Connection) -> list[str]:
        cursor = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        return [row["name"] for row in cursor.fetchall()]

    def _extract_table(
        self, conn: sqlite3.Connection, database_name: str, table_name: str
    ) -> TableSchema:
        columns = self._extract_columns(conn, table_name)
        foreign_keys = self._extract_foreign_keys(conn, table_name)
        return TableSchema(
            table_name=table_name,
            database_name=database_name,
            columns=columns,
            foreign_keys=foreign_keys,
        )

    def _extract_columns(
        self, conn: sqlite3.Connection, table_name: str
    ) -> list[ColumnInfo]:
        cursor = conn.execute(f'PRAGMA table_info("{table_name}")')
        columns = []
        for row in cursor.fetchall():
            col_name = row["name"]
            columns.append(
                ColumnInfo(
                    name=col_name,
                    data_type=row["type"] or "UNKNOWN",
                    is_primary_key=bool(row["pk"]),
                    sample_values=self._sample_values(conn, table_name, col_name),
                )
            )
        return columns

    def _extract_foreign_keys(
        self, conn: sqlite3.Connection, table_name: str
    ) -> list[ForeignKeyInfo]:
        cursor = conn.execute(f'PRAGMA foreign_key_list("{table_name}")')
        return [
            ForeignKeyInfo(from_column=row["from"], to_table=row["table"], to_column=row["to"])
            for row in cursor.fetchall()
        ]

    def _sample_values(
        self, conn: sqlite3.Connection, table_name: str, column_name: str
    ) -> list[str]:
        try:
            cursor = conn.execute(
                f'SELECT DISTINCT "{column_name}" FROM "{table_name}" '
                f'WHERE "{column_name}" IS NOT NULL LIMIT {self.sample_values_per_column}'
            )
            return [str(row[0]) for row in cursor.fetchall()]
        except sqlite3.Error:
            # Some columns (e.g. BLOBs) may not sample cleanly — skip rather than fail extraction.
            return []
