"""Tests for Open-Meteo model deserialization."""

# pylint: disable=redefined-outer-name,no-member

from datetime import timedelta, timezone

import orjson
import pytest

from open_meteo import AirQuality, Forecast

JST = timezone(timedelta(hours=9))
UTC = timezone.utc


@pytest.fixture
def forecast_json() -> bytes:
    """Minimal forecast JSON with JST timezone (utc_offset_seconds=32400)."""
    return orjson.dumps(
        {
            "elevation": 10.0,
            "generationtime_ms": 0.5,
            "latitude": 35.68,
            "longitude": 139.77,
            "utc_offset_seconds": 32400,
            "current_weather": {
                "time": 1743570000,
                "temperature": 20.0,
                "windspeed": 5.0,
                "winddirection": 180,
                "weathercode": 0,
            },
            "hourly": {
                "time": [1743570000, 1743573600],
                "temperature_2m": [20.0, 21.0],
            },
            "daily": {
                "time": [1743534000],
                "temperature_2m_max": [25.0],
                "temperature_2m_min": [15.0],
                "sunrise": [1743552000],
                "sunset": [1743595200],
            },
        }
    )


@pytest.fixture
def forecast_utc_json() -> bytes:
    """Minimal forecast JSON with UTC timezone (utc_offset_seconds=0)."""
    return orjson.dumps(
        {
            "elevation": 10.0,
            "generationtime_ms": 0.5,
            "latitude": 35.68,
            "longitude": 139.77,
            "utc_offset_seconds": 0,
            "hourly": {
                "time": [1743570000],
            },
        }
    )


@pytest.fixture
def air_quality_json() -> bytes:
    """Minimal air quality JSON with JST timezone."""
    return orjson.dumps(
        {
            "elevation": 10.0,
            "generationtime_ms": 0.5,
            "latitude": 35.68,
            "longitude": 139.77,
            "utc_offset_seconds": 32400,
            "current": {
                "time": 1743570000,
                "interval": 3600,
                "european_aqi": 30,
            },
            "hourly": {
                "time": [1743570000, 1743573600],
                "european_aqi": [30, 35],
            },
        }
    )


class TestForecastTimezone:
    """Tests for timezone conversion in Forecast deserialization."""

    def test_tz_field_from_offset(self, forecast_json: bytes) -> None:
        """Test utc_offset_seconds is deserialized as timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.tz == JST

    def test_tz_utc(self, forecast_utc_json: bytes) -> None:
        """Test utc_offset_seconds=0 gives UTC."""
        forecast = Forecast.from_json(forecast_utc_json)
        assert forecast.tz == UTC

    def test_current_weather_time_has_tz(self, forecast_json: bytes) -> None:
        """Test current_weather.time is converted to location timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.current_weather is not None
        assert forecast.current_weather.time.tzinfo == JST

    def test_current_weather_time_instant_preserved(self, forecast_json: bytes) -> None:
        """Test the instant is the same after timezone conversion."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.current_weather is not None
        assert forecast.current_weather.time.timestamp() == 1743570000

    def test_hourly_time_has_tz(self, forecast_json: bytes) -> None:
        """Test hourly.time entries are converted to location timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.hourly is not None
        for dt in forecast.hourly.time:
            assert dt.tzinfo == JST

    def test_hourly_time_instant_preserved(self, forecast_json: bytes) -> None:
        """Test hourly timestamps represent the same instant."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.hourly is not None
        assert forecast.hourly.time[0].timestamp() == 1743570000
        assert forecast.hourly.time[1].timestamp() == 1743573600

    def test_daily_time_has_tz(self, forecast_json: bytes) -> None:
        """Test daily.time entries are converted to location timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.daily is not None
        for dt in forecast.daily.time:
            assert dt.tzinfo == JST

    def test_daily_sunrise_has_tz(self, forecast_json: bytes) -> None:
        """Test daily.sunrise entries are converted to location timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.daily is not None
        assert forecast.daily.sunrise is not None
        for dt in forecast.daily.sunrise:
            assert dt.tzinfo == JST

    def test_daily_sunset_has_tz(self, forecast_json: bytes) -> None:
        """Test daily.sunset entries are converted to location timezone."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.daily is not None
        assert forecast.daily.sunset is not None
        for dt in forecast.daily.sunset:
            assert dt.tzinfo == JST

    def test_daily_sunrise_instant_preserved(self, forecast_json: bytes) -> None:
        """Test sunrise timestamp represents the same instant."""
        forecast = Forecast.from_json(forecast_json)
        assert forecast.daily is not None
        assert forecast.daily.sunrise is not None
        assert forecast.daily.sunrise[0].timestamp() == 1743552000

    def test_no_hourly(self) -> None:
        """Test Forecast without hourly data."""
        data = orjson.dumps(
            {
                "elevation": 10.0,
                "generationtime_ms": 0.5,
                "latitude": 35.68,
                "longitude": 139.77,
                "utc_offset_seconds": 32400,
            }
        )
        forecast = Forecast.from_json(data)
        assert forecast.hourly is None
        assert forecast.daily is None
        assert forecast.current_weather is None
        assert forecast.tz == JST

    def test_daily_without_sunrise_sunset(self) -> None:
        """Test daily forecast without sunrise/sunset fields."""
        data = orjson.dumps(
            {
                "elevation": 10.0,
                "generationtime_ms": 0.5,
                "latitude": 35.68,
                "longitude": 139.77,
                "utc_offset_seconds": 32400,
                "daily": {
                    "time": [1743534000],
                    "temperature_2m_max": [25.0],
                },
            }
        )
        forecast = Forecast.from_json(data)
        assert forecast.daily is not None
        assert forecast.daily.sunrise is None
        assert forecast.daily.sunset is None
        assert forecast.daily.time[0].tzinfo == JST


class TestAirQualityTimezone:
    """Tests for timezone conversion in AirQuality deserialization."""

    def test_tz_field_from_offset(self, air_quality_json: bytes) -> None:
        """Test utc_offset_seconds is deserialized as timezone."""
        aq = AirQuality.from_json(air_quality_json)
        assert aq.tz == JST

    def test_current_time_has_tz(self, air_quality_json: bytes) -> None:
        """Test current.time is converted to location timezone."""
        aq = AirQuality.from_json(air_quality_json)
        assert aq.current is not None
        assert aq.current.time.tzinfo == JST

    def test_current_time_instant_preserved(self, air_quality_json: bytes) -> None:
        """Test the instant is the same after timezone conversion."""
        aq = AirQuality.from_json(air_quality_json)
        assert aq.current is not None
        assert aq.current.time.timestamp() == 1743570000

    def test_hourly_time_has_tz(self, air_quality_json: bytes) -> None:
        """Test hourly.time entries are converted to location timezone."""
        aq = AirQuality.from_json(air_quality_json)
        assert aq.hourly is not None
        for dt in aq.hourly.time:
            assert dt.tzinfo == JST

    def test_hourly_time_instant_preserved(self, air_quality_json: bytes) -> None:
        """Test hourly timestamps represent the same instant."""
        aq = AirQuality.from_json(air_quality_json)
        assert aq.hourly is not None
        assert aq.hourly.time[0].timestamp() == 1743570000
        assert aq.hourly.time[1].timestamp() == 1743573600

    def test_no_current_no_hourly(self) -> None:
        """Test AirQuality without current or hourly data."""
        data = orjson.dumps(
            {
                "elevation": 10.0,
                "generationtime_ms": 0.5,
                "latitude": 35.68,
                "longitude": 139.77,
                "utc_offset_seconds": 32400,
            }
        )
        aq = AirQuality.from_json(data)
        assert aq.current is None
        assert aq.hourly is None
        assert aq.tz == JST
