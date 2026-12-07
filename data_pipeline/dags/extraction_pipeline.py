
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.master import build_master_dataframe

START_DATE = dt.date(2026, 1, 1)
END_DATE = dt.date(2026, 1, 27)


def extract_master_data(
    start: dt.date = START_DATE,
    end: dt.date = END_DATE,
    *,
    force_refresh: bool = True,
) -> pd.DataFrame:
    return build_master_dataframe(
        start.strftime("%d-%m-%Y"),
        end.strftime("%d-%m-%Y"),
        force_refresh=force_refresh,
    )


def main() -> None:
    master_data = extract_master_data()
    print(master_data)


if __name__ == "__main__":
    main()
