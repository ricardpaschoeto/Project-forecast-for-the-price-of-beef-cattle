"""Public climate data sources and builder."""

from .climate_builder import (
    ClimateBuilder,
    get_climate_data,
)
from .inmet_source import (
    InmetClient,
    get_openmeteo_daily,
)
from .noaa_source import (
    NoaaClient,
    get_noaa_oni,
)
from .open_meteo_source import (
    OpenMeteoClient,
    get_precipitation,
)
from .terraclimate_source import (
    TerraClimateClient,
    get_terraclimate_scpdsi,
)

__all__ = [
    "ClimateBuilder",
    "InmetClient",
    "NoaaClient",
    "OpenMeteoClient",
    "TerraClimateClient",
    "get_climate_data",
    "get_noaa_oni",
    "get_openmeteo_daily",
    "get_precipitation",
    "get_terraclimate_scpdsi",
]
