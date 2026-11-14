import pandas as pd
import pytest

from gridfail.features import weather


class FakeResp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if "power" in url:
            hours = pd.date_range(params["start"], pd.Timestamp(params["end"]) + pd.Timedelta(hours=23), freq="h")
            keys = [t.strftime("%Y%m%d%H") for t in hours]
            par = {p: {k: (-999 if i == 0 else 1.0) for i, k in enumerate(keys)} for p in weather.POWER_VARS}
            return FakeResp({"properties": {"parameter": par}})
        hours = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
        return FakeResp({"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in hours],
                                    **{v: [1.0] * len(hours) for v in weather.OM_VARS}}})


def test_open_meteo_chunks_and_cache(tmp_path):
    s = FakeSession()
    df = weather.get_weather(0.3, 32.6, "2023-12-30", "2024-01-02", cache_dir=tmp_path, session=s)
    assert len(s.calls) == 2                      # split at the year boundary
    assert len(df) == 4 * 24 and str(df.index.tz) == "UTC" and list(df.columns) == weather.OM_VARS
    df2 = weather.get_weather(0.3, 32.6, "2023-12-30", "2024-01-02", cache_dir=tmp_path, session=s)
    assert len(s.calls) == 2                      # second call served from cache
    pd.testing.assert_frame_equal(df, df2, check_freq=False)


def test_power_fill_value_becomes_nan(tmp_path):
    df = weather.get_weather(0.3, 32.6, "2024-01-01", "2024-01-01", source="nasa-power",
                             cache_dir=tmp_path, session=FakeSession())
    assert df.iloc[0].isna().all() and df.iloc[1:].notna().all().all()


def test_bad_source(tmp_path):
    with pytest.raises(ValueError):
        weather.get_weather(0, 0, "2024-01-01", "2024-01-01", source="x", cache_dir=tmp_path, session=FakeSession())


@pytest.mark.network
@pytest.mark.parametrize("source", ["open-meteo", "nasa-power"])
def test_live_entebbe(tmp_path, source):
    df = weather.get_weather(0.05, 32.46, "2024-03-01", "2024-03-03", source=source, cache_dir=tmp_path)
    assert len(df) == 72 and df["temperature_2m"].between(10, 40).all()


def test_weather_features_shape_and_lookahead():
    import numpy as np
    idx = pd.date_range("2024-01-01", periods=72, freq="h", tz="UTC")
    df = pd.DataFrame({v: 0.0 for v in weather.OM_VARS}, index=idx)
    df.loc[idx[30], "precipitation"] = 10.0
    t = pd.DatetimeIndex([idx[20], idx[29] + pd.Timedelta(minutes=30), idx[31]])
    x = weather.weather_features(df, t)
    p_now, p_next, p_24 = weather.OM_VARS.index("precipitation"), len(weather.OM_VARS) + weather.OM_VARS.index("precipitation"), 2 * len(weather.OM_VARS)
    assert x.shape == (3, weather.WX_DIM) and x.dtype == np.float32
    assert x[0, p_now] == 0 and x[0, p_next] == 0 and x[0, p_24] == 0          # rain is 10 h ahead: not visible
    assert x[1, p_now] == 0 and x[1, p_next] > 0 and x[1, p_24] == 0           # rain in the next hour: look-ahead only
    assert x[2, p_now] == 0 and x[2, p_next] == 0 and x[2, p_24] > 0           # rain one hour ago: past-24 h sum only
    assert weather.grid_cell(5.61, -0.27) == (5.5, -0.25)
