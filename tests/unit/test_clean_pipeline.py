import datetime as dt

import pandas as pd
import pytest

from data_pipeline.dags.clean_pipeline import DataCleanPipeline, PipelineConfig
from data_pipeline.utils import PipelineLogger


class FakeDataReader:
    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.dataframe = dataframe
        self.calls = []

    def read_range(self, start: dt.date, end: dt.date) -> pd.DataFrame:
        self.calls.append((start, end))
        return self.dataframe.copy()


def test_pipeline_reads_requested_range_cleans_and_saves(tmp_path):
    start = dt.date(2026, 1, 1)
    end = dt.date(2026, 1, 2)
    output_path = tmp_path / "cleaned.csv"
    source = pd.DataFrame(
        {
            "data": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "quality_flag": pd.Series([1, 1], dtype="int64"),
            "price": [300.0, float("nan")],
            "ciclo": ["annual", "annual"],
            "aspecto": ["A", "B"],
            "el nino": ["INEXISTENTE", "FRACO"],
        }
    )
    reader = FakeDataReader(source)
    pipeline = DataCleanPipeline(
        config=PipelineConfig(
            start_date=start,
            end_date=end,
            output_path=str(output_path),
        ),
        data_reader=reader,
        logger=PipelineLogger(name="test.clean_pipeline", console=False),
    )

    result = pipeline.run()

    assert reader.calls == [(start, end)]
    assert result.index.equals(
        pd.date_range(start, end, freq="D", name="data")
    )
    assert result["price"].tolist() == [300.0, 300.0]
    assert result["el nino_encoded"].tolist() == [0, 1]
    assert "el nino" not in result.columns
    assert output_path.exists()


def test_pipeline_rejects_reversed_date_range(tmp_path):
    with pytest.raises(
        ValueError,
        match="The start date must be on or before the end date",
    ):
        DataCleanPipeline(
            config=PipelineConfig(
                start_date=dt.date(2026, 1, 2),
                end_date=dt.date(2026, 1, 1),
                output_path=str(tmp_path / "cleaned.csv"),
            ),
            data_reader=FakeDataReader(pd.DataFrame()),
            logger=PipelineLogger(name="test.clean_pipeline.invalid", console=False),
        )
