"""Local SQLite storage for scored insurance campaign runs."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DB_PATH = Path(__file__).resolve().parent / "outputs" / "insurance_responses.db"


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open the local database and ensure its schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS campaign_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            campaign_name TEXT NOT NULL,
            source_file TEXT NOT NULL,
            created_at TEXT NOT NULL,
            probability_threshold REAL NOT NULL CHECK(probability_threshold >= 0 AND probability_threshold <= 1),
            customer_count INTEGER NOT NULL CHECK(customer_count >= 0),
            predicted_responder_count INTEGER NOT NULL CHECK(predicted_responder_count >= 0)
        );
        CREATE TABLE IF NOT EXISTS scored_customers (
            scored_customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES campaign_runs(run_id) ON DELETE CASCADE,
            source_row INTEGER NOT NULL,
            customer_id TEXT,
            response_probability REAL NOT NULL,
            predicted_response INTEGER NOT NULL CHECK(predicted_response IN (0, 1)),
            customer_data TEXT NOT NULL,
            actual_response INTEGER CHECK(actual_response IN (0, 1)),
            actual_revenue REAL,
            UNIQUE(run_id, source_row)
        );
        CREATE INDEX IF NOT EXISTS idx_scored_customers_run_probability
            ON scored_customers(run_id, response_probability DESC);
        CREATE TABLE IF NOT EXISTS source_customers (
            id INTEGER PRIMARY KEY,
            Gender TEXT NOT NULL,
            Age INTEGER NOT NULL,
            Driving_License INTEGER NOT NULL,
            Region_Code REAL NOT NULL,
            Previously_Insured INTEGER NOT NULL,
            Vehicle_Age TEXT NOT NULL,
            Vehicle_Damage TEXT NOT NULL,
            Annual_Premium REAL NOT NULL,
            Policy_Sales_Channel REAL NOT NULL,
            Vintage INTEGER NOT NULL,
            Response INTEGER NOT NULL CHECK(Response IN (0, 1))
        );
        CREATE INDEX IF NOT EXISTS idx_source_customers_response ON source_customers(Response);
        CREATE INDEX IF NOT EXISTS idx_source_customers_channel ON source_customers(Policy_Sales_Channel);
        """
    )
    # Upgrade databases created by earlier versions without removing saved runs.
    existing_columns = {row["name"] for row in connection.execute("PRAGMA table_info(scored_customers)")}
    if "actual_response" not in existing_columns:
        connection.execute("ALTER TABLE scored_customers ADD COLUMN actual_response INTEGER")
    if "actual_revenue" not in existing_columns:
        connection.execute("ALTER TABLE scored_customers ADD COLUMN actual_revenue REAL")
    return connection


def import_source_dataset(csv_path: Path, db_path: Path = DB_PATH) -> int:
    """Load the project's source CSV into SQLite once; return rows imported."""
    required = [
        "id", "Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
        "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel", "Vintage", "Response",
    ]
    with connect(db_path) as connection:
        existing = int(connection.execute("SELECT COUNT(*) FROM source_customers").fetchone()[0])
        if existing:
            return 0
        data = pd.read_csv(csv_path, usecols=required)
        data.to_sql("source_customers", connection, if_exists="append", index=False, chunksize=10000)
        return len(data)


def save_campaign(
    campaign_name: str,
    source_file: str,
    threshold: float,
    customers: pd.DataFrame,
    probabilities,
    predictions,
    db_path: Path = DB_PATH,
) -> int:
    """Persist one campaign and all scored customer rows atomically."""
    if len(customers) != len(probabilities) or len(customers) != len(predictions):
        raise ValueError("Customer rows, probabilities, and predictions must have matching lengths.")
    clean_name = campaign_name.strip() or "Untitled campaign"
    responder_count = int(sum(predictions))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    customer_json = json.loads(customers.to_json(orient="records", date_format="iso", force_ascii=False))
    customer_id_field = (
        customers["id"].map(_normalize_customer_id).tolist()
        if "id" in customers.columns else [None] * len(customers)
    )

    with connect(db_path) as connection:
        cursor = connection.execute(
            """INSERT INTO campaign_runs
               (campaign_name, source_file, created_at, probability_threshold, customer_count, predicted_responder_count)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (clean_name, Path(source_file).name, now, float(threshold), len(customers), responder_count),
        )
        run_id = int(cursor.lastrowid)
        records = [
            (
                run_id,
                row_number,
                customer_id_field[row_number - 1],
                float(probabilities[row_number - 1]),
                int(predictions[row_number - 1]),
                json.dumps(customer_json[row_number - 1], ensure_ascii=False, allow_nan=False),
            )
            for row_number in range(1, len(customers) + 1)
        ]
        connection.executemany(
            """INSERT INTO scored_customers
               (run_id, source_row, customer_id, response_probability, predicted_response, customer_data)
               VALUES (?, ?, ?, ?, ?, ?)""",
            records,
        )
    return run_id


def list_campaigns(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return campaign summaries, newest first."""
    with connect(db_path) as connection:
        return pd.read_sql_query(
            "SELECT * FROM campaign_runs ORDER BY run_id DESC", connection
        )


def campaign_outcome_summaries(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Summarize saved campaigns and their observed outcomes for the history dashboard."""
    with connect(db_path) as connection:
        return pd.read_sql_query(
            """SELECT r.run_id, r.campaign_name, r.created_at, r.customer_count,
                      COUNT(s.actual_response) AS outcome_count,
                      AVG(CASE WHEN s.actual_response IS NOT NULL THEN s.actual_response END) AS actual_response_rate,
                      AVG(CASE WHEN s.actual_response IS NOT NULL THEN s.response_probability END) AS mean_predicted_probability,
                      SUM(CASE WHEN s.actual_response IS NOT NULL THEN s.actual_revenue END) AS recorded_revenue,
                      COUNT(s.actual_revenue) AS revenue_count
               FROM campaign_runs AS r
               LEFT JOIN scored_customers AS s ON s.run_id = r.run_id
               GROUP BY r.run_id, r.campaign_name, r.created_at, r.customer_count
               ORDER BY r.run_id DESC""",
            connection,
        )


def load_campaign(run_id: int, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return the original input columns plus saved prediction fields."""
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT customer_data, response_probability, predicted_response, actual_response, actual_revenue
               FROM scored_customers WHERE run_id = ? ORDER BY response_probability DESC""",
            (int(run_id),),
        ).fetchall()
    records = []
    for row in rows:
        record = json.loads(row["customer_data"])
        record["response_probability"] = row["response_probability"]
        record["predicted_response"] = row["predicted_response"]
        record["actual_response"] = row["actual_response"]
        record["actual_revenue"] = row["actual_revenue"]
        records.append(record)
    return pd.DataFrame(records)


def update_campaign_outcomes(run_id: int, outcomes: pd.DataFrame, db_path: Path = DB_PATH) -> tuple[int, int]:
    """Match actual outcomes by customer id and update saved campaign rows.

    The outcomes CSV must contain unique, non-empty ``id`` and binary ``Response``
    columns. An optional ``Revenue`` column stores realized revenue per customer.
    Returns (matched customer rows, unmatched outcome rows).
    """
    required = {"id", "Response"}
    missing = required - set(outcomes.columns)
    if missing:
        raise ValueError(f"Outcome data is missing required columns: {', '.join(sorted(missing))}")
    raw_response = outcomes["Response"]
    response = pd.to_numeric(raw_response, errors="coerce")
    invalid_response = raw_response.notna() & raw_response.astype(str).str.strip().ne("") & response.isna()
    if invalid_response.any() or not bool(response.dropna().isin([0, 1]).all()):
        raise ValueError("Response must contain only 0 or 1 values, or be blank for a customer without an outcome yet.")
    # Blank responses are expected in the downloadable template for customers not contacted yet.
    observed_mask = response.notna()
    outcomes = outcomes.loc[observed_mask].copy()
    response = response.loc[observed_mask]
    if outcomes.empty:
        raise ValueError("No actual outcomes were found. Fill at least one Response cell with 0 or 1.")
    if outcomes["id"].isna().any() or outcomes["id"].astype(str).str.strip().eq("").any():
        raise ValueError("Outcome customer IDs cannot be blank.")
    normalized_ids = outcomes["id"].map(_normalize_customer_id)
    if normalized_ids.duplicated().any():
        raise ValueError("Outcome data contains duplicate customer IDs; keep one outcome per customer.")
    if "Revenue" in outcomes.columns:
        revenue = pd.to_numeric(outcomes["Revenue"], errors="coerce")
        if (outcomes["Revenue"].notna() & revenue.isna()).any():
            raise ValueError("Revenue must contain numbers or be blank.")
        revenue_values = revenue.dropna().astype(float)
        if not revenue_values.map(math.isfinite).all() or (revenue_values < 0).any():
            raise ValueError("Revenue must be a non-negative number or blank.")
    else:
        revenue = pd.Series([None] * len(outcomes), index=outcomes.index, dtype=object)

    with connect(db_path) as connection:
        run_customers: dict[str, list[int]] = {}
        for row in connection.execute(
            "SELECT scored_customer_id, customer_id FROM scored_customers WHERE run_id = ?", (int(run_id),)
        ):
            customer_id = _normalize_customer_id(row["customer_id"])
            if customer_id is not None:
                run_customers.setdefault(customer_id, []).append(int(row["scored_customer_id"]))
        updates = []
        matched_count = 0
        for row_index, customer_id in normalized_ids.items():
            matching_rows = run_customers.get(customer_id, [])
            if not matching_rows:
                continue
            actual_revenue = revenue.loc[row_index]
            if actual_revenue is None or pd.isna(actual_revenue):
                actual_revenue = None
            # Ambiguous source IDs are unsafe to join: never update multiple customers silently.
            if len(matching_rows) > 1:
                raise ValueError(f"Customer ID {customer_id!r} appears more than once in this campaign; use a unique ID.")
            updates.append((int(response.loc[row_index]), actual_revenue, matching_rows[0]))
            matched_count += 1
        connection.executemany(
            "UPDATE scored_customers SET actual_response = ?, actual_revenue = COALESCE(?, actual_revenue) WHERE scored_customer_id = ?",
            updates,
        )
    return matched_count, len(outcomes) - matched_count


def _normalize_customer_id(value) -> str | None:
    """Normalize common numeric CSV ID representations without trimming significant zeros."""
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    # CSV readers sometimes turn integer IDs into values such as 123.0.
    if normalized.endswith(".0") and normalized[:-2].isdigit():
        normalized = normalized[:-2]
    return normalized
