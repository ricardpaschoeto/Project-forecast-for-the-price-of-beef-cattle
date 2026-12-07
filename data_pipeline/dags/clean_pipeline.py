"""Clean a date-bounded dataset read from PostgreSQL."""

from __future__ import annotations

import datetime as dt
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd
from dotenv import load_dotenv

if __package__ and __package__.startswith("data_pipeline."):
    from ..utils import PipelineLogger, PostgresDataReader
else:
    data_pipeline_root = Path(__file__).resolve().parents[1]
    if str(data_pipeline_root) not in sys.path:
        sys.path.insert(0, str(data_pipeline_root))
    from utils import PipelineLogger, PostgresDataReader


class DateRangeReader(Protocol):
    """Interface for sources that read rows by an inclusive date range."""

    def read_range(self, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Return rows within the requested date range."""


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for one date-bounded cleaning run."""

    start_date: dt.date
    end_date: dt.date
    output_path: str
    categorical_onehot: list[str] = field(
        default_factory=lambda: ["ciclo", "aspecto"]
    )
    categorical_ordinal: str = "el nino"
    ordinal_mapping: dict[str, int] = field(
        default_factory=lambda: {
            "INEXISTENTE": 0,
            "FRACO": 1,
            "MÉDIO": 2,
            "FORTE": 3,
        }
    )
    save_index: bool = True


class DataCleanPipeline:
    """Read, clean, encode, and save data for a configured date range."""

    def __init__(
        self,
        config: PipelineConfig,
        data_reader: DateRangeReader | None = None,
        logger: PipelineLogger | None = None,
    ) -> None:
        if config.start_date > config.end_date:
            raise ValueError("The start date must be on or before the end date.")

        self.config = config
        self.logger = logger or PipelineLogger(name="data_pipeline.clean")
        self.data_reader = data_reader or PostgresDataReader(logger=self.logger)

    def read(self) -> pd.DataFrame:
        """Read the configured date range from the database."""
        self.logger.info(
            "Reading source rows from %s through %s.",
            self.config.start_date,
            self.config.end_date,
        )
        dataframe = self.data_reader.read_range(
            self.config.start_date,
            self.config.end_date,
        )
        if "data" not in dataframe.columns:
            raise ValueError("The source data must contain a 'data' column.")

        dates = pd.to_datetime(dataframe["data"], errors="raise")
        if dates.isna().any():
            raise ValueError("The 'data' column cannot contain null values.")
        if dates.duplicated().any():
            raise ValueError("The source data contains duplicate dates.")

        dataframe = dataframe.copy()
        dataframe["data"] = dates
        return dataframe.set_index("data").sort_index()

    def save(self, dataframe: pd.DataFrame) -> None:
        """Save the cleaned result to the configured CSV output."""
        output_path = Path(self.config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger.info("Saving cleaned data to %s.", output_path)
        dataframe.to_csv(output_path, index=self.config.save_index)

    def drop_missing_rows(
        self,
        dataframe: pd.DataFrame,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """Drop rows with missing values in the specified columns."""
        if len(columns) == 0:
            return dataframe

        before = len(dataframe)
        cleaned = dataframe.dropna(subset=list(columns))
        self.logger.info(
            "Dropped %s rows with missing integer values.",
            before - len(cleaned),
        )
        return cleaned

    def forward_fill(
        self,
        dataframe: pd.DataFrame,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """Forward-fill selected columns and drop rows still missing values."""
        if len(columns) == 0:
            return dataframe

        cleaned = dataframe.copy()
        columns_to_fill = list(columns)
        cleaned[columns_to_fill] = cleaned[columns_to_fill].ffill()
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=columns_to_fill)
        self.logger.info(
            "Dropped %s rows that remained incomplete after forward fill.",
            before - len(cleaned),
        )
        return cleaned

    def encode_onehot(
        self,
        dataframe: pd.DataFrame,
        columns: Sequence[str],
        drop_first: bool = True,
        dtype: type = int,
    ) -> pd.DataFrame:
        """One-hot encode the configured categorical columns."""
        if not columns:
            return dataframe
        return pd.get_dummies(
            dataframe,
            columns=list(columns),
            drop_first=drop_first,
            dtype=dtype,
        )

    def encode_ordinal(
        self,
        dataframe: pd.DataFrame,
        column: str,
        mapping: dict[str, int] | None = None,
        suffix: str = "_encoded",
        drop_original: bool = True,
    ) -> pd.DataFrame:
        """Map an ordinal column to integer values."""
        if not column:
            return dataframe

        encoding = mapping or self.config.ordinal_mapping
        encoded_column = f"{column}{suffix}"
        dataframe = dataframe.copy()
        dataframe[encoded_column] = dataframe[column].map(encoding)
        if drop_original:
            dataframe = dataframe.drop(columns=[column])
        return dataframe

    def run(self) -> pd.DataFrame:
        """Run the full read-clean-encode-save workflow."""
        dataframe = self.read()
        integer_columns = dataframe.select_dtypes(include=["int64"]).columns
        float_columns = dataframe.select_dtypes(include=["float64"]).columns

        dataframe = self.drop_missing_rows(dataframe, integer_columns)
        dataframe = self.forward_fill(dataframe, float_columns)
        dataframe = self.encode_onehot(
            dataframe,
            self.config.categorical_onehot,
        )
        dataframe = self.encode_ordinal(
            dataframe,
            self.config.categorical_ordinal,
        )

        self.save(dataframe)
        return dataframe


def _default_output_path() -> str:
    sensors_path = Path(__file__).resolve().parents[1] / "sensors"
    return str(sensors_path / "dados_limpos.csv")


def _date_range_from_environment() -> tuple[dt.date, dt.date]:
    start_value = os.environ.get("CLEAN_START_DATE")
    end_value = os.environ.get("CLEAN_END_DATE")
    if not start_value or not end_value:
        raise ValueError(
            "Provide start_date and end_date, or set CLEAN_START_DATE and "
            "CLEAN_END_DATE in the environment."
        )

    try:
        start = dt.date.fromisoformat(start_value)
        end = dt.date.fromisoformat(end_value)
    except ValueError as error:
        raise ValueError(
            "CLEAN_START_DATE and CLEAN_END_DATE must use YYYY-MM-DD format."
        ) from error
    return start, end


def clean(
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> pd.DataFrame:
    """Run the cleaning pipeline for explicit dates or configured environment dates."""
    repository_root = Path(__file__).resolve().parents[2]
    load_dotenv(repository_root / ".env")

    if (start_date is None) != (end_date is None):
        raise ValueError("Both start_date and end_date must be provided together.")
    if start_date is None or end_date is None:
        start_date, end_date = _date_range_from_environment()

    config = PipelineConfig(
        start_date=start_date,
        end_date=end_date,
        output_path=_default_output_path(),
    )
    return DataCleanPipeline(config).run()


if __name__ == "__main__":
    clean()
