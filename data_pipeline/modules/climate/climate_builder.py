from __future__ import annotations

import datetime as dt
from typing import Any, ClassVar

import numpy as np
import pandas as pd

if __package__:
    from .inmet_source import InmetClient
    from .noaa_source import NoaaClient
    from .open_meteo_source import OpenMeteoClient
    from .terraclimate_source import TerraClimateClient
else:
    from data_pipeline.modules.climate.inmet_source import InmetClient
    from data_pipeline.modules.climate.noaa_source import NoaaClient
    from data_pipeline.modules.climate.open_meteo_source import OpenMeteoClient
    from data_pipeline.modules.climate.terraclimate_source import TerraClimateClient


class ClimateBuilder:
    """Orchestrate the climate data sources into a consolidated DataFrame."""

    CLIMATE_COLUMNS: ClassVar[list[str]] = [
        "precip_total_mm",
        "TEMPERATURA",
        "scpdsi",
        "el nino",
    ]

    def __init__(
        self,
        inmet_client: InmetClient | None = None,
        terraclimate_client: TerraClimateClient | None = None,
        noaa_client: NoaaClient | None = None,
        precipitation_client: OpenMeteoClient | None = None,
        logger: Any | None = None,
    ) -> None:
        self.inmet_client = inmet_client or InmetClient()
        self.terraclimate_client = terraclimate_client or TerraClimateClient()
        self.noaa_client = noaa_client or NoaaClient()
        self.precipitation_client = precipitation_client or OpenMeteoClient()
        self.logger = logger

    def build(
        self,
        start: dt.date,
        end: dt.date,
        estacoes_inmet: list[str],
        terraclimate_bbox: dict[str, float],
        terraclimate_scpdsi_nc: str | None = None,
    ) -> pd.DataFrame:
        """Collect, normalize, and combine daily climate data."""
        # Retained for compatibility; current sources use the bbox center and their own data settings.
        _ = estacoes_inmet, terraclimate_scpdsi_nc
        self._validate_period(start, end)
        latitude, longitude = self._get_bbox_center(terraclimate_bbox)

        frames = [
            self._get_temperature(start, end, latitude, longitude),
            self.terraclimate_client.get_scpdsi(
                start=start,
                end=end,
                bbox=terraclimate_bbox,
            ),
            self.noaa_client.get_oni(start, end),
            self.precipitation_client.get_precipitation(
                lat=latitude,
                lon=longitude,
                start_date=start.strftime("%Y-%m-%d"),
                end_date=end.strftime("%Y-%m-%d"),
            ),
        ]
        renamed_frames = [
            self._prepare_frame(frames[0], {"tmed": "TEMPERATURA"}),
            self._prepare_frame(frames[1], {}),
            self._prepare_frame(frames[2], {"el_nino": "el nino"}),
            self._prepare_frame(frames[3], {"precipitation_mm": "precip_total_mm"}),
        ]
        return self._merge_frames(renamed_frames, start, end)

    def _get_temperature(
        self,
        start: dt.date,
        end: dt.date,
        latitude: float,
        longitude: float,
    ) -> pd.DataFrame:
        return self.inmet_client.get_daily(
            latitude=latitude,
            longitude=longitude,
            start=start,
            end=end,
        )

    def _prepare_frame(
        self,
        frame: pd.DataFrame,
        column_map: dict[str, str],
    ) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))

        prepared = frame.rename(columns=column_map).copy()
        prepared.index = pd.to_datetime(prepared.index)
        prepared.index.name = "date"
        return prepared.sort_index()

    def _merge_frames(
        self,
        frames: list[pd.DataFrame],
        start: dt.date,
        end: dt.date,
    ) -> pd.DataFrame:
        date_index = pd.date_range(start=start, end=end, freq="D", name="date")
        result = pd.DataFrame(index=date_index)
        for frame in frames:
            result = result.join(frame, how="left")

        for column in self.CLIMATE_COLUMNS:
            if column not in result.columns:
                result[column] = np.nan

        return result[self.CLIMATE_COLUMNS]

    def _get_bbox_center(self, bbox: dict[str, float]) -> tuple[float, float]:
        required_keys = {"min_lat", "max_lat", "min_lon", "max_lon"}
        missing_keys = required_keys.difference(bbox)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"Bounding box is missing required fields: {missing}")

        latitude = (bbox["min_lat"] + bbox["max_lat"]) / 2
        longitude = (bbox["min_lon"] + bbox["max_lon"]) / 2
        return latitude, longitude

    def _validate_period(self, start: dt.date, end: dt.date) -> None:
        if start > end:
            raise ValueError("The start date must be on or before the end date.")


def get_climate_data(
    start: dt.date,
    end: dt.date,
    estacoes_inmet: list[str],
    terraclimate_bbox: dict[str, float],
    terraclimate_scpdsi_nc: str | None = None,
) -> pd.DataFrame:
    """Build the consolidated climate data block through a compatible facade.

    ``estacoes_inmet`` and ``terraclimate_scpdsi_nc`` are retained for
    compatibility with the master builder. Current clients use the bounding
    box center and their own data settings.
    """
    return ClimateBuilder().build(
        start=start,
        end=end,
        estacoes_inmet=estacoes_inmet,
        terraclimate_bbox=terraclimate_bbox,
        terraclimate_scpdsi_nc=terraclimate_scpdsi_nc,
    )


def main():
    from utils.logger import PipelineLogger

    logger = PipelineLogger()
    start = dt.date(2020, 1, 1)
    end = dt.date(2026, 9, 30)

    bbox = {
        "min_lon": -53.5,
        "max_lon": -45.8,
        "min_lat": -19.5,
        "max_lat": -12.0,
    }

    df = get_climate_data(
        start=start,
        end=end,
        estacoes_inmet=["A123"],
        terraclimate_bbox=bbox,
        logger=logger,
    )

    print(df)


if __name__ == "__main__":
    main()
