import datetime as dt

import pandas as pd
import pytest

from data_pipeline.modules.macro import (
    bcb_source,
    ecb_source,
    fred_source,
    ibge_source,
    lpr_source,
    macro_builder,
)


class FakeResponse:
    def __init__(self, content=b"", text=None, json_data=None):
        self.content = content
        self.text = text if text is not None else content.decode("utf-8")
        self._json_data = json_data
        self.apparent_encoding = "utf-8"
        self.encoding = None

    def json(self):
        return self._json_data

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def _disable_cache(monkeypatch, module):
    monkeypatch.setattr(module, "read_cache", lambda _path: None)
    monkeypatch.setattr(module, "write_cache", lambda _data, _path: None)


def test_bcb_source_fetches_usd_brl_series(monkeypatch):
    _disable_cache(monkeypatch, bcb_source)
    session = FakeSession(
        FakeResponse(
            json_data=[
                {"data": "05/12/2026", "valor": "5,4321"},
                {"data": "06/12/2026", "valor": "5,5000"},
            ]
        )
    )
    result = bcb_source.BcbSource(session=session).fetch_usd_brl(
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 6),
        force_refresh=True,
    )

    assert result.loc["2026-12-05", "value"] == 5.4321
    assert result.loc["2026-12-06", "value"] == 5.5
    assert ".sgs.1/" in session.calls[0][0]
    assert session.calls[0][1]["params"]["dataInicial"] == "27/11/2026"


def test_bcb_source_fills_weekend_usd_brl_from_previous_quote(monkeypatch):
    _disable_cache(monkeypatch, bcb_source)
    session = FakeSession(
        FakeResponse(
            json_data=[{"data": "04/12/2026", "valor": "5,6934"}]
        )
    )

    result = bcb_source.BcbSource(session=session).fetch_usd_brl(
        dt.date(2026, 12, 6),
        dt.date(2026, 12, 6),
        force_refresh=True,
    )

    assert result.loc["2026-12-06", "value"] == 5.6934
    assert session.calls[0][1]["params"]["dataFinal"] == "06/12/2026"


def test_bcb_source_chunks_historical_requests(monkeypatch):
    _disable_cache(monkeypatch, bcb_source)
    session = FakeSession(
        FakeResponse(
            json_data=[{"data": "01/01/2010", "valor": "1,75"}]
        ),
        FakeResponse(
            json_data=[{"data": "01/01/2020", "valor": "4,02"}]
        ),
    )

    bcb_source.BcbSource(session=session).fetch_usd_brl(
        dt.date(2010, 1, 1),
        dt.date(2020, 1, 1),
        force_refresh=True,
    )

    assert len(session.calls) == 2
    first_end = dt.datetime.strptime(
        session.calls[0][1]["params"]["dataFinal"],
        "%d/%m/%Y",
    ).date()
    second_start = dt.datetime.strptime(
        session.calls[1][1]["params"]["dataInicial"],
        "%d/%m/%Y",
    ).date()
    assert second_start == first_end + dt.timedelta(days=1)


def test_bcb_source_expands_last_selic_observation_to_requested_days(
    monkeypatch,
):
    _disable_cache(monkeypatch, bcb_source)
    session = FakeSession(
        FakeResponse(
            json_data=[
                {"data": "05/12/2026", "valor": "15,00"},
                {"data": "10/12/2026", "valor": "14,75"},
            ]
        )
    )
    result = bcb_source.BcbSource(session=session).fetch_series(
        dt.date(2026, 12, 5),
        dt.date(2026, 12, 12),
        force_refresh=True,
    )

    assert result.index.min() == pd.Timestamp("2026-12-05")
    assert result.index.max() == pd.Timestamp("2026-12-12")
    assert result.loc["2026-12-09", "value"] == 15.0
    assert result.loc["2026-12-10", "value"] == 14.75
    assert session.calls[0][1]["params"]["dataInicial"] == "05/12/2026"


def test_fred_source_expands_monthly_observation_to_daily_range(monkeypatch):
    _disable_cache(monkeypatch, fred_source)
    session = FakeSession(
        FakeResponse(
            content=b"observation_date,FEDFUNDS\n2026-11-01,3.88\n"
        )
    )
    result = fred_source.FredSource(session=session).fetch_series(
        dt.date(2026, 11, 12),
        dt.date(2026, 11, 13),
        force_refresh=True,
    )

    assert result["value"].tolist() == [3.88, 3.88]
    assert session.calls[0][1]["params"]["cosd"] == "2026-11-01"


def test_ecb_csv_parser_reads_deposit_facility_rate():
    content = (
        b"TIME_PERIOD,OBS_VALUE\n"
        b"2026-12-01,2.00\n"
        b"2026-12-02,2.00\n"
        b"2026-12-03,.\n"
    )

    result = ecb_source.EcbCsvParser.parse(content)

    assert result["value"].tolist() == [2.0, 2.0]
    assert result.index.name == "date"


def test_pbc_parser_extracts_listing_dates_and_both_lpr_rates():
    listing = """
    <a href="/path/2026112008255480718/index.html">
      2026 LPR announcement
    </a>
    """
    announcement = (
        "<div>2026年11月20日，1年期LPR为3.0%，"
        "5年期以上LPR为3.5%。</div>"
    )

    links = lpr_source.PbcLprParser.parse_listing(listing)
    rates = lpr_source.PbcLprParser.parse_announcement(announcement)

    assert links == [
        (
            dt.date(2026, 11, 20),
            "/path/2026112008255480718/index.html",
        )
    ]
    assert rates == (3.0, 3.5)


def test_lpr_source_carries_previous_rate_forward(monkeypatch):
    _disable_cache(monkeypatch, lpr_source)
    listing = """
    <a href="/path/2026102008303870640/index.html">October LPR</a>
    <a href="/path/2026112008255480718/index.html">November LPR</a>
    """
    session = FakeSession(
        FakeResponse(text=listing),
        FakeResponse(text="1年期LPR为3.1%，5年期以上LPR为3.6%。"),
        FakeResponse(text="1年期LPR为3.0%，5年期以上LPR为3.5%。"),
    )

    result = lpr_source.LprSource(session=session).fetch_series(
        dt.date(2026, 11, 15),
        dt.date(2026, 11, 25),
        force_refresh=True,
    )

    assert result.loc["2026-11-19", "lpr_1y"] == 3.1
    assert result.loc["2026-11-20", "lpr_1y"] == 3.0
    assert result.loc["2026-11-20", "lpr_5y"] == 3.5


def test_ibge_parser_repeats_monthly_and_quarterly_values_daily():
    ipca_records = [
        {"D3C": "Mês (Código)", "V": "Valor"},
        {"D3C": "202610", "V": "0.14"},
    ]
    gdp_records = [
        {"D3C": "Trimestre (Código)", "V": "Valor"},
        {"D3C": "202603", "V": "0.4"},
    ]

    monthly = ibge_source.IbgeSidraParser.parse(
        ipca_records,
        "ipca",
        dt.date(2026, 10, 15),
        dt.date(2026, 10, 16),
    )
    quarterly = ibge_source.IbgeSidraParser.parse(
        gdp_records,
        "pib_brasil",
        dt.date(2026, 7, 15),
        dt.date(2026, 9, 30),
    )

    assert monthly["value"].tolist() == [0.14, 0.14]
    assert quarterly["value"].nunique() == 1
    assert quarterly["value"].iloc[0] == 0.4
    assert "/c11255/90707" in ibge_source.IbgeSidraParser.request_url(
        "pib_brasil",
        dt.date(2026, 7, 1),
        dt.date(2026, 9, 30),
    )
    assert "/c11255/90687" in ibge_source.IbgeSidraParser.request_url(
        "pib_agro",
        dt.date(2026, 7, 1),
        dt.date(2026, 9, 30),
    )


def test_macro_builder_returns_all_requested_macro_series(monkeypatch):
    class FakeDailySource:
        def __init__(self, value):
            self.value = value

        def fetch_series(self, *args):
            index = pd.DatetimeIndex([dt.date(2026, 12, 1)], name="date")
            return pd.DataFrame({"value": [self.value]}, index=index)

    class FakeLprSource:
        def fetch_series(self, *args):
            index = pd.date_range("2026-12-01", periods=1, name="date")
            return pd.DataFrame(
                {"lpr_1y": [3.0], "lpr_5y": [3.5]},
                index=index,
            )

    class FakeBcbSource:
        def fetch_usd_brl(self, *args):
            return FakeDailySource(5.4).fetch_series()

        def fetch_series(self, *args):
            return FakeDailySource(15.0).fetch_series()

    class FakeIbgeSource:
        def fetch_series(self, indicator, *args):
            return FakeDailySource(
                {"ipca": 0.2, "pib_brasil": 0.4, "pib_agro": 1.2}[indicator]
            ).fetch_series()

    monkeypatch.setattr(macro_builder, "BcbSource", FakeBcbSource)
    monkeypatch.setattr(macro_builder, "FredSource", lambda: FakeDailySource(3.8))
    monkeypatch.setattr(macro_builder, "EcbSource", lambda: FakeDailySource(2.0))
    monkeypatch.setattr(macro_builder, "LprSource", FakeLprSource)
    monkeypatch.setattr(macro_builder, "IbgeSource", FakeIbgeSource)

    result = macro_builder.get_macro_data(
        dt.date(2026, 12, 1),
        dt.date(2026, 12, 2),
    )

    assert list(result.columns) == [
        "dolar_brl",
        "selic",
        "Taxa_EUA",
        "Taxa_EU",
        "Taxa_china",
        "Taxa_china_5y",
        "ipca",
        "pib_brasil",
        "pib_agro",
    ]
    assert result.loc["2026-12-02", "pib_agro"] == 1.2
    assert result.loc["2026-12-02", "Taxa_china_5y"] == 3.5


@pytest.mark.parametrize(
    "source",
    [
        bcb_source.BcbSource(),
        ecb_source.EcbSource(),
        fred_source.FredSource(),
        ibge_source.IbgeSource(),
        lpr_source.LprSource(),
    ],
)
def test_macro_sources_reject_reversed_date_ranges(source):
    with pytest.raises(ValueError, match="start date"):
        if isinstance(source, ibge_source.IbgeSource):
            source.fetch_series(
                "ipca",
                dt.date(2026, 12, 2),
                dt.date(2026, 12, 1),
            )
        else:
            source.fetch_series(
                dt.date(2026, 12, 2),
                dt.date(2026, 12, 1),
            )
