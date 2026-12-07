import pandas as pd
import pytest

from data_pipeline.utils import PipelineLogger, PostgresDataLoader


def create_loader() -> PostgresDataLoader:
    return PostgresDataLoader(
        database_url="postgresql+psycopg2://user:password@localhost:5432/test_db",
        logger=PipelineLogger(name="test.postgres_loader", console=False),
    )


def test_load_dataframe_requires_data_column():
    loader = create_loader()

    with pytest.raises(ValueError, match="must contain a 'data' column"):
        loader.load_dataframe(pd.DataFrame({"value": [1.0]}))


def test_load_dataframe_rejects_duplicate_dates():
    loader = create_loader()
    dataframe = pd.DataFrame(
        {
            "data": ["2026-01-01", "2026-01-01"],
            "boi_negociado": [300.0, 301.0],
        }
    )

    with pytest.raises(ValueError, match="unique dates per load"):
        loader.load_dataframe(dataframe)


def test_loader_requires_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ValueError, match="Set DATABASE_URL"):
        PostgresDataLoader()
