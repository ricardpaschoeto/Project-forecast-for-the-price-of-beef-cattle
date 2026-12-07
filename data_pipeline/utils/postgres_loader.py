from __future__ import annotations

import datetime as dt
import os
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
)
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    MetaData,
    Table,
    Text,
    create_engine,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.schema import CreateSchema

from .logger import PipelineLogger


def _parse_database_url(database_url: str | None):
    configured_url = database_url or os.environ.get("DATABASE_URL")
    if not configured_url:
        raise ValueError("Set DATABASE_URL to configure the PostgreSQL connection.")

    url = make_url(configured_url)
    if url.get_backend_name() != "postgresql":
        raise ValueError("DATABASE_URL must use a PostgreSQL driver.")
    if not url.database:
        raise ValueError("DATABASE_URL must include a target database name.")
    return url


class PostgresDataLoader:
    """Create the target PostgreSQL database and upsert tabular data."""

    def __init__(
        self,
        database_url: str | None = None,
        schema: str = "public",
        table_name: str = "dados",
        logger: PipelineLogger | None = None,
    ) -> None:
        self.url = _parse_database_url(database_url)
        database_name = self.url.database
        if not database_name:
            raise ValueError("DATABASE_URL must include a target database name.")

        self.database_name = database_name
        self.schema = schema
        self.table_name = table_name
        self.logger = logger or PipelineLogger(name="data_pipeline.postgres")

    def load_dataframe(self, dataframe: pd.DataFrame) -> int:
        """Create or update rows, using the `data` column as the primary key."""
        if dataframe.empty:
            raise ValueError("Cannot load an empty DataFrame.")
        if "data" not in dataframe.columns:
            raise ValueError("The DataFrame must contain a 'data' column.")
        if any(not isinstance(column, str) or not column for column in dataframe.columns):
            raise ValueError("All DataFrame column names must be non-empty strings.")

        frame = dataframe.copy()
        dates = pd.to_datetime(frame["data"], errors="raise")
        if dates.isna().any():
            raise ValueError("The 'data' column cannot contain null values.")
        frame["data"] = dates.dt.date
        if frame["data"].duplicated().any():
            raise ValueError("The 'data' column must contain unique dates per load.")

        self._create_database_if_missing()
        engine = create_engine(self.url, pool_pre_ping=True)
        try:
            self._ensure_table(engine, frame)
            rows_loaded = self._upsert_rows(engine, frame)
        finally:
            engine.dispose()

        self.logger.info(
            "Upserted %s rows into %s.%s.",
            rows_loaded,
            self.schema,
            self.table_name,
        )
        return rows_loaded

    def _create_database_if_missing(self) -> None:
        admin_engine = create_engine(
            self.url.set(database="postgres"),
            isolation_level="AUTOCOMMIT",
            pool_pre_ping=True,
        )
        try:
            with admin_engine.connect() as connection:
                exists = connection.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :database_name"),
                    {"database_name": self.database_name},
                ).scalar_one_or_none()
                if exists is None:
                    quoted_name = connection.dialect.identifier_preparer.quote(
                        self.database_name
                    )
                    connection.exec_driver_sql(f"CREATE DATABASE {quoted_name}")
                    self.logger.info(
                        "Created PostgreSQL database %s.",
                        self.database_name,
                    )
        finally:
            admin_engine.dispose()

    def _ensure_table(self, engine: Engine, frame: pd.DataFrame) -> None:
        metadata = MetaData()
        columns = [
            Column(
                name,
                self._column_type(name, frame[name]),
                primary_key=name == "data",
                nullable=name != "data",
            )
            for name in frame.columns
        ]
        table = Table(
            self.table_name,
            metadata,
            *columns,
            schema=self.schema,
        )

        with engine.begin() as connection:
            connection.execute(CreateSchema(self.schema, if_not_exists=True))
            table.create(connection, checkfirst=True)

            inspector = inspect(connection)
            existing_columns = {
                column["name"]
                for column in inspector.get_columns(
                    self.table_name,
                    schema=self.schema,
                )
            }
            if "data" not in existing_columns:
                raise RuntimeError(
                    f"Existing table {self.schema}.{self.table_name} "
                    "does not contain the required 'data' column."
                )

            preparer = connection.dialect.identifier_preparer
            qualified_table = (
                f"{preparer.quote_schema(self.schema)}."
                f"{preparer.quote(self.table_name)}"
            )
            for column in frame.columns:
                if column not in existing_columns:
                    type_sql = self._column_type(column, frame[column]).compile(
                        dialect=connection.dialect
                    )
                    quoted_column = preparer.quote(column)
                    connection.exec_driver_sql(
                        f"ALTER TABLE {qualified_table} "
                        f"ADD COLUMN {quoted_column} {type_sql}"
                    )

            primary_key = inspect(connection).get_pk_constraint(
                self.table_name,
                schema=self.schema,
            )
            primary_key_columns = primary_key.get("constrained_columns") or []
            if primary_key_columns and "data" not in primary_key_columns:
                raise RuntimeError(
                    f"Existing table {self.schema}.{self.table_name} "
                    "has a primary key other than 'data'."
                )
            if not primary_key_columns:
                quoted_data = preparer.quote("data")
                connection.exec_driver_sql(
                    f"ALTER TABLE {qualified_table} ADD PRIMARY KEY ({quoted_data})"
                )

    def _upsert_rows(self, engine: Engine, frame: pd.DataFrame) -> int:
        table = Table(
            self.table_name,
            MetaData(),
            schema=self.schema,
            autoload_with=engine,
        )
        records = self._to_records(frame)
        rows_loaded = 0

        with engine.begin() as connection:
            for offset in range(0, len(records), 500):
                batch = records[offset : offset + 500]
                statement = postgres_insert(table).values(batch)
                update_values = {
                    column: getattr(statement.excluded, column)
                    for column in frame.columns
                    if column != "data"
                }
                if update_values:
                    statement = statement.on_conflict_do_update(
                        index_elements=[table.c.data],
                        set_=update_values,
                    )
                else:
                    statement = statement.on_conflict_do_nothing(
                        index_elements=[table.c.data]
                    )
                result = connection.execute(statement)
                if result.rowcount is not None and result.rowcount >= 0:
                    rows_loaded += result.rowcount
                else:
                    rows_loaded += len(batch)

        return rows_loaded

    @staticmethod
    def _column_type(name: str, series: pd.Series[Any]) -> Any:
        if name == "data":
            return Date()
        if is_bool_dtype(series.dtype):
            return Boolean()
        if is_integer_dtype(series.dtype):
            return BigInteger()
        if is_float_dtype(series.dtype):
            return Float()
        if is_datetime64_any_dtype(series.dtype):
            return DateTime()
        return Text()

    @staticmethod
    def _to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for values in frame.itertuples(index=False, name=None):
            record: dict[str, Any] = {}
            for column, value in zip(frame.columns, values):
                if pd.isna(value):
                    record[column] = None
                elif isinstance(value, np.generic):
                    record[column] = value.item()
                else:
                    record[column] = value
            records.append(record)
        return records


class PostgresDataReader:
    """Read database rows constrained to an inclusive date range."""

    def __init__(
        self,
        database_url: str | None = None,
        schema: str = "public",
        table_name: str = "dados",
        logger: PipelineLogger | None = None,
    ) -> None:
        self.url = _parse_database_url(database_url)
        self.schema = schema
        self.table_name = table_name
        self.logger = logger or PipelineLogger(name="data_pipeline.postgres")

    def read_range(self, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Return rows whose `data` values are between start and end, inclusive."""
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        engine = create_engine(self.url, pool_pre_ping=True)
        try:
            table = Table(
                self.table_name,
                MetaData(),
                schema=self.schema,
                autoload_with=engine,
            )
            if "data" not in table.c:
                raise RuntimeError(
                    f"Table {self.schema}.{self.table_name} "
                    "does not contain a 'data' column."
                )
            statement = (
                select(table)
                .where(table.c.data.between(start, end))
                .order_by(table.c.data)
            )
            with engine.connect() as connection:
                dataframe = pd.read_sql_query(statement, connection)
        finally:
            engine.dispose()

        if dataframe.empty:
            raise ValueError(
                f"No rows found in {self.schema}.{self.table_name} "
                f"for the requested date range {start} through {end}."
            )
        self.logger.info(
            "Read %s rows from %s.%s.",
            len(dataframe),
            self.schema,
            self.table_name,
        )
        return dataframe
