"""Madden-Julian Oscillation (MJO) live tracker via NOAA PSL OMI index.

Uses the official NOAA PSL OLR-based MJO Index (Kiladis et al., 2014).
In Wheeler-Hendon (RMM) phase space: RMM1 ≈ PC2, RMM2 ≈ -PC1.
Phases 2-3 (Indian Ocean) strongly enhance Sri Lanka rainfall and flood risk;
Phases 6-7 (Western Pacific) suppress local convection.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import requests

from . import cache

OMI_URL = "https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt"

PHASE_REGIONS = {
    1: "West Hem. & Africa",
    2: "Western Indian Ocean",
    3: "Eastern Indian Ocean",
    4: "Maritime Continent (W)",
    5: "Maritime Continent (E)",
    6: "Western Pacific",
    7: "West-Central Pacific",
    8: "West Hem. & Africa",
}


def _phase_from_rmm(rmm1: float, rmm2: float) -> int:
    """Map (RMM1, RMM2) coordinates to standard Wheeler-Hendon MJO phase 1..8."""
    angle = math.degrees(math.atan2(rmm2, rmm1))  # -180 .. +180
    # Phase 1: [-180, -135), Phase 2: [-135, -90), ..., Phase 8: [135, 180]
    idx = int(math.floor((angle + 180.0) / 45.0)) + 1
    return max(1, min(8, idx))


def fetch_mjo(max_age_hours: float = 12.0) -> pd.DataFrame:
    """Return daily MJO OMI history with RMM-aligned coordinates and phase."""
    cached = cache.get("mjo_omi", {"url": OMI_URL}, max_age_hours)
    if cached is not None:
        text = cached["text"]
    else:
        try:
            resp = requests.get(OMI_URL, timeout=20)
            resp.raise_for_status()
            text = resp.text
            cache.put("mjo_omi", {"url": OMI_URL}, {"text": text})
        except requests.RequestException:
            return pd.DataFrame()

    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
            pc1, pc2, amp = float(parts[3]), float(parts[4]), float(parts[5])
        except ValueError:
            continue
        # Kiladis et al. (2014) alignment to Wheeler-Hendon RMM space
        rmm1, rmm2 = pc2, -pc1
        rows.append(
            dict(
                date=pd.Timestamp(year=yr, month=mo, day=dy),
                pc1=pc1,
                pc2=pc2,
                rmm1=rmm1,
                rmm2=rmm2,
                amp=amp,
                phase=_phase_from_rmm(rmm1, rmm2),
                active=amp >= 1.0,
            )
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def mjo_implication(phase: int, amp: float) -> dict[str, str]:
    """Translate MJO phase & amplitude into Sri Lanka convective guidance."""
    region = PHASE_REGIONS.get(phase, f"Phase {phase}")
    if amp < 1.0:
        return dict(
            label="Weak / Inactive MJO",
            region=region,
            tone="info",
            summary=(
                f"MJO amplitude is <b>{amp:.2f}</b> (&lt; 1.0, inside the unit circle), "
                "so sub-seasonal MJO forcing over Sri Lanka is currently weak. Local monsoon "
                "circulation and ENSO background state dominate."
            ),
        )
    if phase in (2, 3):
        return dict(
            label=f"Active Phase {phase} · Wet / Flood-Enhancing",
            region=region,
            tone="rose",
            summary=(
                f"Active MJO pulse (amplitude <b>{amp:.2f}</b>) over the <b>{region}</b>. "
                "Phases 2–3 strongly favour enhanced deep convection, heavy rainfall bursts, "
                "and elevated flash-flood risk across Sri Lanka over the next 1–2 weeks."
            ),
        )
    if phase in (6, 7):
        return dict(
            label=f"Active Phase {phase} · Dry / Suppressed",
            region=region,
            tone="warn",
            summary=(
                f"Active MJO pulse (amplitude <b>{amp:.2f}</b>) over the <b>{region}</b>. "
                "Phases 6–7 typically suppress Indian Ocean convection, favouring drier and "
                "hotter-than-normal spells across Sri Lanka."
            ),
        )
    return dict(
        label=f"Active Phase {phase} · Transitional",
        region=region,
        tone="info",
        summary=(
            f"Active MJO pulse (amplitude <b>{amp:.2f}</b>) in <b>{region}</b>. "
            "Transitional phase for Sri Lanka — watch for eastward progression toward "
            "Phases 2–3 (wet) or 6–7 (dry)."
        ),
    )
