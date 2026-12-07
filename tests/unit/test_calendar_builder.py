import datetime as dt

import pandas as pd

from data_pipeline.modules.seasonality import get_calendar_features


def test_calendar_features_cover_each_requested_day_and_covid_start():
    result = get_calendar_features(
        dt.date(2020, 3, 10),
        dt.date(2020, 3, 12),
    )

    assert result.index.equals(
        pd.date_range("2020-03-10", "2020-03-12", freq="D", name="date")
    )
    assert result["CovidPeriodFlag"].tolist() == [0, 1, 1]


def test_calendar_features_mark_new_year_and_monthly_weight():
    result = get_calendar_features(
        dt.date(2021, 1, 1),
        dt.date(2021, 1, 1),
    )

    assert result.loc["2021-01-01", "ano_novo_flag"] == 1
    assert result.loc["2021-01-01", "sazonal_carne_weight"] == 1.15
