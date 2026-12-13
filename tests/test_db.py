import pytest

from insightforge.db import Database, SQLGuardError, validate_sql


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "DROP TABLE orders",
    "UPDATE orders SET status='x'",
    "INSERT INTO orders VALUES (1)",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x",
    "",
])
def test_rejects_non_select(sql):
    with pytest.raises(SQLGuardError):
        validate_sql(sql)


def test_semicolon_inside_string_is_fine():
    assert validate_sql("SELECT ';' AS s;") == "SELECT ';' AS s"


def test_select_runs_and_truncates(db_path):
    db = Database(db_path, max_rows=10)
    res = db.execute("SELECT order_id FROM orders")
    assert res.columns == ["order_id"] and len(res.rows) == 10 and res.truncated


def test_cte_cannot_write(db_path):
    db = Database(db_path)
    with pytest.raises(Exception):
        db.execute("WITH x AS (SELECT 1) DELETE FROM orders")


def test_timeout(db_path):
    db = Database(db_path, timeout_s=0.2)
    slow = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c) SELECT COUNT(*) FROM c"
    with pytest.raises(SQLGuardError, match="time limit"):
        db.execute(slow)


def test_schema_context_has_metrics(db_path):
    ctx = Database(db_path).schema_context()
    assert "### orders" in ctx and "net_revenue" in ctx and "'North'" in ctx
