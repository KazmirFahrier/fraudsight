"""The SQL features and the pandas features must agree on every transaction."""
from pathlib import Path
import numpy as np
import pytest
from src.data import make_synthetic
from src.train import engineer

duckdb = pytest.importorskip("duckdb")
SQL = Path(__file__).resolve().parents[1] / "sql" / "features.sql"


def test_sql_equals_pandas_row_by_row():
    txns = make_synthetic(n=20_000, n_cards=1_000)
    txns.insert(0, "txn_id", range(len(txns)))
    con = duckdb.connect()
    con.register("txns", txns)
    sql = con.execute(SQL.read_text()).df().sort_values("txn_id")
    py = engineer(txns).sort_values("txn_id")
    for a, b in [("count_prior_24h", "count_prior"), ("spend_prior_24h", "spend_prior"),
                 ("txns_prior_lifetime", "txns_prior_lifetime"), ("log_amount", "log_amount"),
                 ("hour", "hour")]:
        np.testing.assert_allclose(sql[a].to_numpy(float), py[b].to_numpy(float), atol=1e-8)
