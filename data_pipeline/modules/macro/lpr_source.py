from __future__ import annotations

import datetime as dt
import re
from html.parser import HTMLParser
from typing import ClassVar
from urllib.parse import urljoin

import pandas as pd
import requests
from utils.cache_utils import cache_file, read_cache, write_cache


class _PbcHTMLParser(HTMLParser):
    """Collect visible text and links from a PBOC HTML document."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._anchor_text: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._anchor_text = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)
        if self._href is not None:
            self._anchor_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            text = " ".join("".join(self._anchor_text).split())
            self.links.append((self._href, text))
            self._href = None
            self._anchor_text = []


class PbcLprParser:
    """Extract LPR announcement links and one-year/five-year rates."""

    _ARTICLE_PATH: ClassVar[re.Pattern[str]] = re.compile(
        r"/(\d{8})\d*/index\.html$"
    )
    _ONE_YEAR: ClassVar[re.Pattern[str]] = re.compile(
        r"1\s*年期\s*LPR\s*为\s*([0-9]+(?:\.[0-9]+)?)\s*%"
    )
    _FIVE_YEAR: ClassVar[re.Pattern[str]] = re.compile(
        r"5\s*年期(?:以上)?\s*LPR\s*为\s*([0-9]+(?:\.[0-9]+)?)\s*%"
    )

    @classmethod
    def parse_listing(cls, html: str) -> list[tuple[dt.date, str]]:
        parser = _PbcHTMLParser()
        parser.feed(html)
        announcements: list[tuple[dt.date, str]] = []
        for href, text in parser.links:
            match = cls._ARTICLE_PATH.search(href)
            if match is None or "LPR" not in text.upper():
                continue
            date = dt.datetime.strptime(match.group(1), "%Y%m%d").date()
            announcements.append((date, href))
        return sorted(set(announcements))

    @classmethod
    def parse_announcement(cls, html: str) -> tuple[float, float]:
        parser = _PbcHTMLParser()
        parser.feed(html)
        text = " ".join(" ".join(parser.text).split())
        one_year = cls._ONE_YEAR.search(text)
        five_year = cls._FIVE_YEAR.search(text)
        if one_year is None or five_year is None:
            raise ValueError("The PBOC announcement does not contain both LPR rates.")
        return float(one_year.group(1)), float(five_year.group(1))


class LprSource:
    """Fetch both China loan prime rates from PBOC announcement HTML."""

    URL = (
        "https://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125440/"
        "3876551/index.html"
    )
    SERIES_ID = "LPR_1Y_AND_5Y"
    REQUEST_HEADERS: ClassVar[dict[str, str]] = {"Accept": "text/html"}

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: int = 30,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout

    def fetch_series(
        self,
        start: dt.date,
        end: dt.date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        cache_path = cache_file("pboc", self.SERIES_ID, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        listing_response = self._session.get(
            self.URL,
            headers=self.REQUEST_HEADERS,
            timeout=self._timeout,
        )
        listing_response.raise_for_status()
        listing_response.encoding = (
            listing_response.apparent_encoding or "gb18030"
        )
        announcements = PbcLprParser.parse_listing(listing_response.text)
        if not announcements:
            raise ValueError("No LPR announcement links were found on the PBOC page.")

        relevant = [item for item in announcements if item[0] <= end]
        if not relevant:
            return self._empty_daily(start, end)
        previous = [item for item in relevant if item[0] < start]
        in_range = [item for item in relevant if start <= item[0] <= end]
        selected = ([previous[-1]] if previous else []) + in_range

        observations: list[tuple[pd.Timestamp, float, float]] = []
        for date, href in selected:
            response = self._session.get(
                urljoin(self.URL, href),
                headers=self.REQUEST_HEADERS,
                timeout=self._timeout,
            )
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "gb18030"
            one_year, five_year = PbcLprParser.parse_announcement(response.text)
            observations.append((pd.Timestamp(date), one_year, five_year))

        if not observations:
            return self._empty_daily(start, end)
        values = pd.DataFrame(
            observations,
            columns=["date", "lpr_1y", "lpr_5y"],
        ).set_index("date")
        daily_index = pd.date_range(start=start, end=end, freq="D", name="date")
        expanded = values.reindex(values.index.union(daily_index)).sort_index().ffill()
        result = expanded.reindex(daily_index)
        if not result.empty:
            write_cache(result, cache_path)
        return result

    @staticmethod
    def _empty_daily(start: dt.date, end: dt.date) -> pd.DataFrame:
        index = pd.date_range(start=start, end=end, freq="D", name="date")
        return pd.DataFrame(
            {
                "lpr_1y": pd.Series(index=index, dtype=float),
                "lpr_5y": pd.Series(index=index, dtype=float),
            },
            index=index,
        )
