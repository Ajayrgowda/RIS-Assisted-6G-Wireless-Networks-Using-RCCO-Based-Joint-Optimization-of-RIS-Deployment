"""
Wireless Propagation Engine for Rural Karnataka Digital Twin.
Implements:
1. Okumura-Hata Path Loss Model (Rural, Suburban, Urban)
2. 3GPP TR 38.901 Rural Macro (RMa) Propagation Standard
3. Reference Signal Received Power (RSRP) computation
4. Signal Quality Classification & QoS metrics
"""

import math
from typing import Dict, Any, Tuple, Optional


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Computes great-circle distance between two geographic coordinates in kilometers.
    """
    R = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def okumura_hata_path_loss(
    distance_km: float,
    frequency_mhz: float = 1800.0,
    hb: float = 35.0,
    hm: float = 1.5,
    area_type: str = "rural"
) -> float:
    """
    Calculates Path Loss (dB) using the standard Okumura-Hata Model.
    
    Parameters:
    - distance_km: Distance between BS and UE (km)
    - frequency_mhz: Carrier frequency in MHz (150 - 2000 MHz)
    - hb: Base station effective antenna height in meters (30 - 200m)
    - hm: Mobile device antenna height in meters (1 - 10m)
    - area_type: 'rural', 'suburban', or 'urban'
    """
    d = max(distance_km, 0.01)  # Minimum 10m to avoid log(0)
    f = max(frequency_mhz, 150.0)

    # Mobile antenna correction factor a(hm)
    a_hm = (1.1 * math.log10(f) - 0.7) * hm - (1.56 * math.log10(f) - 0.8)

    # Base Urban Path Loss
    pl_urban = (
        69.55 +
        26.16 * math.log10(f) -
        13.82 * math.log10(hb) -
        a_hm +
        (44.9 - 6.55 * math.log10(hb)) * math.log10(d)
    )

    if area_type.lower() == "rural":
        # Standard open rural area correction factor
        pl_rural = pl_urban - 4.78 * (math.log10(f) ** 2) + 18.33 * math.log10(f) - 40.94
        return max(pl_rural, 40.0)
    elif area_type.lower() == "suburban":
        # Suburban area correction factor
        pl_suburban = pl_urban - 2.0 * ((math.log10(f / 28.0)) ** 2) - 5.4
        return max(pl_suburban, 40.0)
    else:
        return max(pl_urban, 40.0)


def three_gpp_rma_path_loss(
    distance_km: float,
    frequency_ghz: float = 1.8,
    hbs: float = 35.0,
    hut: float = 1.5,
    is_los: bool = True
) -> float:
    """
    Calculates Path Loss (dB) using 3GPP TR 38.901 Rural Macro (RMa) model (5G/6G).
    
    Parameters:
    - distance_km: 2D distance in kilometers
    - frequency_ghz: Carrier frequency in GHz (0.5 - 30 GHz)
    - hbs: Base station height in meters (default 35m)
    - hut: User terminal height in meters (default 1.5m)
    - is_los: Line of Sight condition (True / False)
    """
    d2d_m = max(distance_km * 1000.0, 10.0)
    d3d_m = math.sqrt(d2d_m ** 2 + (hbs - hut) ** 2)
    fc = max(frequency_ghz, 0.5)
    h_avg = 5.0  # Average building/tree height in rural Karnataka

    # 3GPP RMa LOS formulation
    pl1 = (
        20.0 * math.log10(40.0 * math.pi * d3d_m * fc / 3.0) +
        min(0.03 * (h_avg ** 1.72), 10.0) * math.log10(d3d_m) -
        min(0.044 * (h_avg ** 1.72), 14.77) +
        0.002 * math.log10(h_avg) * d3d_m
    )

    if is_los:
        return max(pl1, 35.0)

    # 3GPP RMa NLOS formulation
    w = 20.0  # Average street width
    pl_nlos = (
        161.04 - 7.1 * math.log10(w) + 7.5 * math.log10(h_avg) -
        (24.37 - 3.7 * ((h_avg / hbs) ** 2)) * math.log10(hbs) +
        (43.42 - 3.1 * math.log10(hbs)) * (math.log10(d3d_m) - 3.0) +
        20.0 * math.log10(fc) -
        (3.2 * ((math.log10(11.75 * hut)) ** 2) - 4.97)
    )
    return max(pl_nlos, pl1)


def calculate_rsrp(
    tx_power_dbm: float = 43.0,
    tx_gain_dbi: float = 15.0,
    rx_gain_dbi: float = 0.0,
    path_loss_db: float = 90.0,
    cable_loss_db: float = 2.0,
    shadowing_db: float = 0.0,
    bandwidth_mhz: float = 20.0
) -> float:
    """
    Calculates Reference Signal Received Power (RSRP in dBm).
    In 3GPP LTE/NR, RSRP is the average power per Resource Element (RE).
    P_tx_RE = P_tx_total - 10 * log10(N_subcarriers).
    For 20 MHz bandwidth, N_subcarriers = 1200 (100 Resource Blocks * 12).
    RSRP = P_tx_RE + G_tx + G_rx - PathLoss - CableLoss - Shadowing.
    """
    # Number of subcarriers based on channel bandwidth
    n_subcarriers = int(bandwidth_mhz * 60)  # e.g., 20 MHz -> 1200 subcarriers
    re_backoff_db = 10.0 * math.log10(max(n_subcarriers, 12))
    p_re_tx = tx_power_dbm - re_backoff_db

    return p_re_tx + tx_gain_dbi + rx_gain_dbi - path_loss_db - cable_loss_db - shadowing_db


# Standard Signal Thresholds based on 3GPP and TRAI QoS guidelines
# Mutually exclusive, non-overlapping categories:
# - Strong: RSRP >= -85 dBm
# - Moderate: -100 dBm <= RSRP < -85 dBm
# - Weak: -115 dBm <= RSRP < -100 dBm
# - Very Weak / Coverage Gap: RSRP < -115 dBm
# - Unknown: Missing or invalid signal estimate
SIGNAL_THRESHOLDS = {
    "Strong": {
        "key": "Strong",
        "min_rsrp": -85.0,
        "max_rsrp": 0.0,
        "label": "Strong (RSRP >= -85 dBm)",
        "color": "#00C853",       # Vibrant Green
        "fill_color": "#69F0AE",
        "badge": "🟢 Strong",
        "threshold_str": "RSRP >= -85 dBm",
        "qos": "Excellent broadband; 4K video, 5G full bandwidth, low latency (< 25ms)",
        "throughput_mbps": "40 - 150 Mbps"
    },
    "Moderate": {
        "key": "Moderate",
        "min_rsrp": -100.0,
        "max_rsrp": -85.0,
        "label": "Moderate (-100 <= RSRP < -85 dBm)",
        "color": "#FFD600",      # Bright Amber / Yellow
        "fill_color": "#FFFF8D",
        "badge": "🟡 Moderate",
        "threshold_str": "-100 dBm <= RSRP < -85 dBm",
        "qos": "Good broadband; HD video, VoIP calling, regular web browsing (25 - 50ms)",
        "throughput_mbps": "15 - 40 Mbps"
    },
    "Weak": {
        "key": "Weak",
        "min_rsrp": -115.0,
        "max_rsrp": -100.0,
        "label": "Weak (-115 <= RSRP < -100 dBm)",
        "color": "#FF6D00",      # Deep Orange
        "fill_color": "#FFD180",
        "badge": "🟠 Weak",
        "threshold_str": "-115 dBm <= RSRP < -100 dBm",
        "qos": "Fringe coverage; voice calls may drop, high packet jitter (> 100ms)",
        "throughput_mbps": "1 - 10 Mbps"
    },
    "Uncovered": {
        "key": "Uncovered",
        "min_rsrp": -999.0,
        "max_rsrp": -115.0,
        "label": "Very Weak / Coverage Gap (RSRP < -115 dBm)",
        "color": "#D50000",      # Crimson Red
        "fill_color": "#FF8A80",
        "badge": "🔴 Very Weak / Gap",
        "threshold_str": "RSRP < -115 dBm",
        "qos": "Out of range of active mobile towers; no cellular service",
        "throughput_mbps": "0 Mbps"
    },
    "Unknown": {
        "key": "Unknown",
        "min_rsrp": None,
        "max_rsrp": None,
        "label": "Unknown / Unavailable",
        "color": "#78909C",      # Slate Gray
        "fill_color": "#CFD8DC",
        "badge": "⚪ Unknown",
        "threshold_str": "Missing / Invalid Estimate",
        "qos": "No verified tower telemetry or empirical drive-test data available",
        "throughput_mbps": "Not Measured"
    }
}


def classify_signal(rsrp_dbm: Optional[float]) -> Dict[str, Any]:
    """
    Classifies an RSRP value into standardized, mutually exclusive signal categories:
    - Strong: RSRP >= -85 dBm
    - Moderate: -100 dBm <= RSRP < -85 dBm
    - Weak: -115 dBm <= RSRP < -100 dBm
    - Very Weak / Coverage Gap: RSRP < -115 dBm
    - Unknown: Missing or invalid estimate
    """
    if rsrp_dbm is None:
        return SIGNAL_THRESHOLDS["Unknown"]

    try:
        val = float(rsrp_dbm)
        if math.isnan(val) or math.isinf(val):
            return SIGNAL_THRESHOLDS["Unknown"]
    except (ValueError, TypeError):
        return SIGNAL_THRESHOLDS["Unknown"]

    if val >= -85.0:
        return SIGNAL_THRESHOLDS["Strong"]
    elif val >= -100.0:
        return SIGNAL_THRESHOLDS["Moderate"]
    elif val >= -115.0:
        return SIGNAL_THRESHOLDS["Weak"]
    else:
        return SIGNAL_THRESHOLDS["Uncovered"]


classify_rsrp = classify_signal


def compute_coverage_radius_km(
    tx_power_dbm: float = 43.0,
    frequency_mhz: float = 1800.0,
    hb: float = 35.0,
    threshold_rsrp_dbm: float = -85.0,
    area_type: str = "rural",
    bandwidth_mhz: float = 20.0
) -> float:
    """
    Binary search inversion to calculate maximum distance (km) for a target RSRP.
    """
    low_d = 0.05
    high_d = 30.0
    
    # Target path loss for this RSRP threshold
    n_subcarriers = int(bandwidth_mhz * 60)
    re_backoff_db = 10.0 * math.log10(max(n_subcarriers, 12))
    p_re_tx = tx_power_dbm - re_backoff_db
    target_pl = p_re_tx + 13.0 - threshold_rsrp_dbm

    for _ in range(35):
        mid_d = (low_d + high_d) / 2.0
        pl = okumura_hata_path_loss(mid_d, frequency_mhz, hb=hb, area_type=area_type)
        if pl < target_pl:
            low_d = mid_d
        else:
            high_d = mid_d

    return round(mid_d, 2)
