from src.data.schema_extractor import ColumnInfo, ForeignKeyInfo, TableSchema, quote_identifier
from src.generation.prompt_builder import build_sql_prompt


def test_quote_identifier_only_quotes_when_needed():
    assert quote_identifier("account_id") == "account_id"
    assert quote_identifier("Date") == "Date"
    assert quote_identifier("order") == "`order`"
    assert quote_identifier("aCL IgG") == "`aCL IgG`"
    assert quote_identifier("T-BIL") == "`T-BIL`"


def test_to_text_quotes_table_columns_and_foreign_keys():
    table = TableSchema(
        table_name="order",
        database_name="financial",
        columns=[ColumnInfo("order_id", "INTEGER", True), ColumnInfo("First Date", "DATE", False)],
        foreign_keys=[ForeignKeyInfo("account_id", "account", "account_id"), ForeignKeyInfo("ID", "Patient", None)],
    )
    text = table.to_text()
    assert "- ID -> Patient\n" in text + "\n"
    assert "Table: `order`" in text
    assert "- `First Date` (DATE)" in text
    assert "- order_id (INTEGER) [PK]" in text
    assert "- account_id -> account.account_id" in text


def test_retry_note_reflects_whether_schema_was_expanded():
    expanded = build_sql_prompt("q", "", "ctx", [], prior_attempt_note="no such column: x")
    fixed = build_sql_prompt("q", "", "ctx", [], prior_attempt_note="no such column: x", schema_expanded=False)
    assert "has been expanded" in expanded[1]["content"]
    assert "has been expanded" not in fixed[1]["content"]
    assert "no such column: x" in fixed[1]["content"]
