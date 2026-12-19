"""Live 14-day district weather, wind, moisture, heat stress & soil moisture via Open-Meteo.

Fetches all 25 Sri Lanka district centroids in a single batched HTTP request
(free, no API key) and caches the response for 3 hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from . import cache

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _heat_status(hi_c: float) -> str:
    if pd.isna(hi_c):
        return "Unknown"
    if hi_c >= 41.0:
        return "Extreme Caution"
    if hi_c >= 37.0:
        return "High Heat Stress"
    if hi_c >= 33.0:
        return "Moderate Heat"
    return "Comfortable"


def _compass_dir(deg: float) -> str:
    if pd.isna(deg):
        return "—"
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int((deg + 22.5) // 45) % 8]


def fetch_district_forecast(
    meta: dict[str, dict],
    days: int = 14,
    max_age_hours: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(district_summary, daily_series)`` for all districts in ``meta``.

    Falls back cleanly to empty DataFrames if Open-Meteo is unreachable.
    """
    regions = sorted(meta.keys())
    if not regions:
        return pd.DataFrame(), pd.DataFrame()

    lats = ",".join(f"{meta[r]['lat']:.3f}" for r in regions)
    lons = ",".join(f"{meta[r]['lon']:.3f}" for r in regions)
    params = {
        "latitude": lats,
        "longitude": lons,
        "daily": (
            "precipitation_sum,temperature_2m_max,apparent_temperature_max,"
            "et0_fao_evapotranspiration,wind_speed_10m_max,wind_gusts_10m_max,"
            "wind_direction_10m_dominant,relative_humidity_2m_mean"
        ),
        "hourly": "soil_moisture_3_to_9cm,soil_moisture_9_to_27cm",
        "forecast_days": days,
        "timezone": "Asia/Colombo",
    }

    cached = cache.get("openmeteo_fc_v2", {"regions": len(regions), "days": days}, max_age_hours)
    if cached is not None:
        payload = cached
    else:
        try:
            resp = requests.get(FORECAST_URL, params=params, timeout=25)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                payload = [payload]
            cache.put("openmeteo_fc_v2", {"regions": len(regions), "days": days}, payload)
        except (requests.RequestException, ValueError):
            return pd.DataFrame(), pd.DataFrame()

    if not isinstance(payload, list) or len(payload) != len(regions):
        return pd.DataFrame(), pd.DataFrame()

    sum_rows = []
    daily_rows = []
    for region, item in zip(regions, payload):
        d = item.get("daily", {})
        h = item.get("hourly", {})
        dates = pd.to_datetime(d.get("time", []))
        if len(dates) == 0:
            continue

        n = len(dates)
        precip = np.array(d.get("precipitation_sum", [np.nan] * n), dtype=float)
        tmax = np.array(d.get("temperature_2m_max", [np.nan] * n), dtype=float)
        hi = np.array(d.get("apparent_temperature_max", [np.nan] * n), dtype=float)
        et0 = np.array(d.get("et0_fao_evapotranspiration", [np.nan] * n), dtype=float)
        wind_max = np.array(d.get("wind_speed_10m_max", [np.nan] * n), dtype=float)
        gust_max = np.array(d.get("wind_gusts_10m_max", [np.nan] * n), dtype=float)
        wind_dir = np.array(d.get("wind_direction_10m_dominant", [np.nan] * n), dtype=float)
        rh_mean = np.array(d.get("relative_humidity_2m_mean", [np.nan] * n), dtype=float)

        # Hourly root-zone soil moisture (m3/m3 -> volumetric %) aggregated to daily mean
        h_times = pd.to_datetime(h.get("time", []))
        sm_top = np.array(h.get("soil_moisture_3_to_9cm", []), dtype=float)
        sm_mid = np.array(h.get("soil_moisture_9_to_27cm", []), dtype=float)
        if len(h_times) and len(sm_top) == len(h_times) and len(sm_mid) == len(h_times):
            sm_root = np.nanmean(np.vstack([sm_top, sm_mid]), axis=0) * 100.0
            sm_daily = (
                pd.Series(sm_root, index=h_times)
                .resample("D")
                .mean()
                .reindex(dates)
                .to_numpy(dtype=float)
            )
            cur_sm = float(np.nanmean(sm_root[:24])) if len(sm_root) >= 24 else float(np.nanmean(sm_root))
        else:
            sm_daily = np.full(n, np.nan)
            cur_sm = float("nan")

        short = region.replace(" District", "")
        rain_7d = float(np.nansum(precip[:7]))
        rain_14d = float(np.nansum(precip))
        et0_7d = float(np.nansum(et0[:7]))
        hi_max = float(np.nanmax(hi[:7])) if n else float("nan")
        tmax_max = float(np.nanmax(tmax[:7])) if n else float("nan")
        w_7d_max = float(np.nanmax(wind_max[:7])) if n else float("nan")
        g_7d_max = float(np.nanmax(gust_max[:7])) if n else float("nan")
        # Circular mean wind direction over next 7 days
        w_rad = np.deg2rad(wind_dir[:7][~np.isnan(wind_dir[:7])])
        if len(w_rad):
            dom_deg = float((np.rad2deg(np.arctan2(np.mean(np.sin(w_rad)), np.mean(np.cos(w_rad)))) + 360.0) % 360.0)
        else:
            dom_deg = float("nan")
        rh_7d = float(np.nanmean(rh_mean[:7])) if n else float("nan")

        sum_rows.append(
            dict(
                region=region,
                name=short,
                zone=meta[region]["zone"],
                lat=meta[region]["lat"],
                lon=meta[region]["lon"],
                rain_7d_mm=round(rain_7d, 1),
                rain_14d_mm=round(rain_14d, 1),
                tmax_max_c=round(tmax_max, 1),
                heat_index_max_c=round(hi_max, 1),
                et0_7d_mm=round(et0_7d, 1),
                water_balance_7d_mm=round(rain_7d - et0_7d, 1),
                soil_moisture_pct=round(cur_sm, 1) if not np.isnan(cur_sm) else np.nan,
                rh_mean_pct=round(rh_7d, 1) if not np.isnan(rh_7d) else np.nan,
                wind_max_kmh=round(w_7d_max, 1) if not np.isnan(w_7d_max) else np.nan,
                gust_max_kmh=round(g_7d_max, 1) if not np.isnan(g_7d_max) else np.nan,
                wind_dir_deg=round(dom_deg, 0) if not np.isnan(dom_deg) else np.nan,
                wind_dir_card=_compass_dir(dom_deg),
                heat_status=_heat_status(hi_max),
            )
        )

        for i, dt in enumerate(dates):
            daily_rows.append(
                dict(
                    region=region,
                    name=short,
                    date=dt,
                    precip_mm=float(precip[i]),
                    tmax_c=float(tmax[i]),
                    heat_index_c=float(hi[i]),
                    et0_mm=float(et0[i]),
                    wind_max_kmh=float(wind_max[i]),
                    gust_max_kmh=float(gust_max[i]),
                    wind_dir_deg=float(wind_dir[i]),
                    rh_mean_pct=float(rh_mean[i]),
                    soil_moisture_pct=float(sm_daily[i]),
                )
            )

    return pd.DataFrame(sum_rows), pd.DataFrame(daily_rows)


def fetch_ocean_wind_grid(max_age_hours: float = 3.0) -> pd.DataFrame:
    """Fetch a 6x6 synoptic wind grid covering Sri Lanka & surrounding Indian Ocean.

    Covers lat 5.2..10.2 N, lon 78.2..83.2 E in a single batched Open-Meteo call
    so wind-flow arrows span both land and the surrounding ocean seamlessly.
    """
    grid_lats = np.linspace(5.2, 10.2, 6)
    grid_lons = np.linspace(78.2, 83.2, 6)
    pts = [(round(float(la), 2), round(float(lo), 2)) for la in grid_lats for lo in grid_lons]

    cached = cache.get("openmeteo_ocean_wind_v1", {"n": len(pts)}, max_age_hours)
    if cached is not None:
        payload = cached
    else:
        params = {
            "latitude": ",".join(f"{la:.2f}" for la, _ in pts),
            "longitude": ",".join(f"{lo:.2f}" for _, lo in pts),
            "daily": "wind_speed_10m_max,wind_gusts_10m_max,wind_direction_10m_dominant",
            "forecast_days": 7,
            "timezone": "Asia/Colombo",
        }
        try:
            resp = requests.get(FORECAST_URL, params=params, timeout=25)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                payload = [payload]
            cache.put("openmeteo_ocean_wind_v1", {"n": len(pts)}, payload)
        except (requests.RequestException, ValueError):
            return pd.DataFrame()

    if not isinstance(payload, list) or len(payload) != len(pts):
        return pd.DataFrame()

    rows = []
    for (la, lo), item in zip(pts, payload):
        d = item.get("daily", {})
        w_arr = np.array(d.get("wind_speed_10m_max", []), dtype=float)
        g_arr = np.array(d.get("wind_gusts_10m_max", []), dtype=float)
        dir_arr = np.array(d.get("wind_direction_10m_dominant", []), dtype=float)
        if not len(w_arr):
            continue
        valid_dir = dir_arr[~np.isnan(dir_arr)]
        if len(valid_dir):
            rad = np.deg2rad(valid_dir)
            dom_deg = float((np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) + 360.0) % 360.0)
        else:
            dom_deg = float("nan")
        rows.append(
            dict(
                lat=la,
                lon=lo,
                wind_max_kmh=round(float(np.nanmax(w_arr)), 1),
                gust_max_kmh=round(float(np.nanmax(g_arr)), 1) if len(g_arr) else np.nan,
                wind_dir_deg=round(dom_deg, 0) if not np.isnan(dom_deg) else np.nan,
                wind_dir_card=_compass_dir(dom_deg),
            )
        )
    return pd.DataFrame(rows)
