"""Every table the app creates has Row Level Security on.

Supabase exposes the public schema through its REST API; without RLS anyone with the
project's public key could read or change these tables. The app connects as the table
owner, which RLS does not restrict.
"""

from __future__ import annotations

import contextlib
import re

import pandas as pd
import pytest

from src.auth import users
from src.bi import export
from src.extraction import store
from src.forecasting import volume_repository
from src.hauliers import scorecard
from src.rag import vector_store

SCHEMAS = {
    "app_users": users.SCHEMA_SQL,
    "shipping_documents": store.SCHEMA_SQL,
    "container_volumes": volume_repository.VOLUMES_SCHEMA_SQL,
    "haulier_deliveries": scorecard.SCHEMA_SQL,
    "document_chunks": vector_store.SCHEMA_SQL,
}


@pytest.mark.parametrize("table", sorted(SCHEMAS))
def test_schema_enables_rls(table):
    sql = SCHEMAS[table]
    assert re.search(rf"CREATE TABLE IF NOT EXISTS {table}\b", sql)
    assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in sql


class _FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.log.append(sql)

    def executemany(self, sql, rows):
        self.log.append(sql)


class _FakeConn:
    def __init__(self, has_reader: bool):
        self.log: list[str] = []
        self.has_reader = has_reader
        self.raw = self

    def execute(self, sql, params=None):
        row = (1,) if self.has_reader else None
        return type("Result", (), {"fetchone": lambda _self: row})()

    def transaction(self):
        return contextlib.nullcontext()

    def cursor(self):
        return _FakeCursor(self.log)

    def close(self):
        pass


@pytest.mark.parametrize("has_reader", [False, True])
def test_bi_tables_enable_rls(monkeypatch, has_reader):
    conn = _FakeConn(has_reader)
    monkeypatch.setattr(export, "PgConnection", lambda dsn: conn)
    tables = {"bi_example": pd.DataFrame({"a": [1, 2]}), "bi_other": pd.DataFrame({"b": ["x"]})}

    export.write_postgres(tables, "postgresql://unused")

    for name in tables:
        assert f'ALTER TABLE "{name}" ENABLE ROW LEVEL SECURITY' in conn.log
        policy = [s for s in conn.log if s.startswith(f'CREATE POLICY bi_read ON "{name}"')]
        assert len(policy) == (1 if has_reader else 0)
