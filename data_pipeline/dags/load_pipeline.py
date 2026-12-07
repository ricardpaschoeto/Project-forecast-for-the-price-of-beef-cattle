from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dags.extraction_pipeline import extract_master_data
from utils import PipelineLogger, PostgresDataLoader

load_dotenv(REPOSITORY_ROOT / ".env")


def load_extracted_data() -> int:
    """Extract the consolidated dataset and upsert it into PostgreSQL."""
    logger = PipelineLogger(name="data_pipeline.load")
    loader = PostgresDataLoader(logger=logger)
    master_data = extract_master_data()
    return loader.load_dataframe(master_data)


def main() -> None:
    rows_loaded = load_extracted_data()
    print(f"Finished loading {rows_loaded} rows into PostgreSQL.")


if __name__ == "__main__":
    main()
