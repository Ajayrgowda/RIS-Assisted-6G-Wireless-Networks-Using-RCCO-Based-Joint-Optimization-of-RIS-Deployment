"""
Spatial RF Heatmap & Non-Overlapping Cellular Coverage Grid Generator for Rural Karnataka Digital Twin.

Implements:
1. Common Geographic Grid Discretization clipped to district administrative boundaries.
2. 3GPP TR 38.901 Rural Macro (RMa) RSRP calculation with strongest serving-cell selection.
3. Mutually exclusive, non-overlapping coverage zone classification (Strong, Moderate, Weak, Very Weak, Unknown).
4. Direct GeoJSON polygon feature layer generation for crisp, non-overlapping Folium map rendering.
5. Grid diagnostic statistics summary excluding Unknown cells from the valid percentage denominator.
"""

import math
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from shapely.geometry import shape, Point, box, mapping
from src.propagation_models import (
    haversine_distance_km,
    three_gpp_rma_path_loss,
    classify_signal,
    SIGNAL_THRESHOLDS
)
from src.data_loader import get_district_feature, get_district_bounds_and_center


def generate_classified_coverage_grid(
    district_name: str,
    towers_df: pd.DataFrame,
    grid_resolution: int = 30,
    carrier_freq_mhz: float = 1800.0,
    bandwidth_mhz: float = 20.0,
    tx_gain_dbi: float = 15.0,
    cable_loss_db: float = 2.0,
    ris_panels: Optional[List[Any]] = None
) -> Dict[str, Any]:
    """
    Partitions the district into a common geographic grid of small mutually exclusive cells,
    computes the strongest predicted RSRP per cell using 3GPP RMa propagation,
    and assigns each cell to exactly ONE mutually exclusive coverage category.

    Categories:
    - Strong: RSRP >= -85 dBm (Green)
    - Moderate: -100 dBm <= RSRP < -85 dBm (Yellow)
    - Weak: -115 dBm <= RSRP < -100 dBm (Orange)
    - Very Weak / Coverage Gap: RSRP < -115 dBm (Red)
    - Unknown: Missing or invalid signal estimate (Neutral Grey)

    Returns:
    - geojson: FeatureCollection of clipped non-overlapping polygon cells with styling and tooltips.
    - summary: Diagnostic statistics with counts and percentages.
    """
    # Get district boundary geometry
    dist_feat = get_district_feature(district_name)
    if dist_feat:
        dist_poly = shape(dist_feat["geometry"])
        minx, miny, maxx, maxy = dist_poly.bounds  # minx=lon, miny=lat
    else:
        center, bounds = get_district_bounds_and_center(district_name)
        miny, minx = bounds[0]
        maxy, maxx = bounds[1]
        dist_poly = box(minx, miny, maxx, maxy)

    lat_step = (maxy - miny) / grid_resolution
    lon_step = (maxx - minx) / grid_resolution

    # Pre-calculate subcarrier RE backoff
    n_subcarriers = int(bandwidth_mhz * 60)
    re_backoff_db = 10.0 * math.log10(max(n_subcarriers, 12))

    # Extract tower arrays
    has_towers = len(towers_df) > 0
    if has_towers:
        tower_lats = towers_df["lat"].values
        tower_lons = towers_df["lon"].values
        tower_pwrs = towers_df["tx_power_dbm"].values
        tower_heights = towers_df["antenna_height_m"].values
        tower_ids = towers_df["site_id"].values
        tower_ops = towers_df["operator"].values
        tower_dict = {str(k): v for k, v in towers_df.set_index("site_id").to_dict(orient="index").items()}
    else:
        tower_dict = {}

    features = []
    category_counts = {
        "Strong": 0,
        "Moderate": 0,
        "Weak": 0,
        "Uncovered": 0,
        "Unknown": 0
    }

    # Helper imports for RIS reflection if RIS panels are provided
    compute_angular_attenuation = None
    compute_cascaded_path_loss = None
    if ris_panels and len(ris_panels) > 0:
        try:
            from src.ris_engine import compute_angular_attenuation, compute_cascaded_path_loss
        except ImportError:
            compute_angular_attenuation = None
            compute_cascaded_path_loss = None

    for i in range(grid_resolution):
        c_lat_min = miny + i * lat_step
        c_lat_max = miny + (i + 1) * lat_step
        c_lat = (c_lat_min + c_lat_max) / 2.0

        for j in range(grid_resolution):
            c_lon_min = minx + j * lon_step
            c_lon_max = minx + (j + 1) * lon_step
            c_lon = (c_lon_min + c_lon_max) / 2.0

            cell_box = box(c_lon_min, c_lat_min, c_lon_max, c_lat_max)

            # Spatial boundary clipping
            if dist_poly is not None:
                if not dist_poly.intersects(cell_box):
                    continue
                try:
                    clipped_geom = cell_box.intersection(dist_poly)
                except Exception:
                    continue

                if clipped_geom.is_empty or clipped_geom.area <= 0:
                    continue
                if clipped_geom.geom_type not in ["Polygon", "MultiPolygon"]:
                    continue
            else:
                clipped_geom = cell_box

            # Signal Strength Calculation
            if not has_towers:
                best_rsrp = None
                serving_id = "None"
                serving_op = "None"
                serving_dist = None
            else:
                # Fast vectorized Haversine distance from cell centroid to all towers
                d_lat = np.radians(tower_lats - c_lat)
                d_lon = np.radians(tower_lons - c_lon)
                a = np.sin(d_lat / 2.0) ** 2 + np.cos(np.radians(c_lat)) * np.cos(np.radians(tower_lats)) * np.sin(d_lon / 2.0) ** 2
                dists_km = 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))

                # Candidate serving tower selection within radio propagation horizon (<= 20 km)
                nearby_mask = dists_km <= 20.0
                if not np.any(nearby_mask):
                    min_dist_km = float(np.min(dists_km))
                    min_idx = int(np.argmin(dists_km))
                    serving_id = str(tower_ids[min_idx])
                    serving_op = str(tower_ops[min_idx])
                    serving_dist = round(min_dist_km, 2)

                    if min_dist_km > 28.0:
                        # Beyond physical reach of any terrestrial base station -> Coverage Gap
                        best_rsrp = -130.0
                    else:
                        # Marginal extreme distance path loss
                        pl = three_gpp_rma_path_loss(
                            distance_km=min_dist_km,
                            frequency_ghz=carrier_freq_mhz / 1000.0,
                            hbs=float(tower_heights[min_idx]),
                            is_los=False
                        )
                        p_re_tx = float(tower_pwrs[min_idx]) - re_backoff_db
                        best_rsrp = p_re_tx + tx_gain_dbi - pl - cable_loss_db
                else:
                    nearby_idx = np.where(nearby_mask)[0]
                    best_rsrp = -999.0
                    serving_id = "None"
                    serving_op = "None"
                    serving_dist = None

                    for idx in nearby_idx:
                        d_km = float(dists_km[idx])
                        is_los = (d_km < 1.0)
                        pl = three_gpp_rma_path_loss(
                            distance_km=d_km,
                            frequency_ghz=carrier_freq_mhz / 1000.0,
                            hbs=float(tower_heights[idx]),
                            is_los=is_los
                        )
                        p_re_tx = float(tower_pwrs[idx]) - re_backoff_db
                        cur_rsrp = p_re_tx + tx_gain_dbi - pl - cable_loss_db

                        if cur_rsrp > best_rsrp:
                            best_rsrp = cur_rsrp
                            serving_id = str(tower_ids[idx])
                            serving_op = str(tower_ops[idx])
                            serving_dist = round(d_km, 2)

            # Optional RIS reflection contribution in Scenario B
            if best_rsrp is not None and ris_panels and compute_angular_attenuation and compute_cascaded_path_loss:
                best_p_ris_mw = 0.0
                for ris in ris_panels:
                    d_ris_cell = haversine_distance_km(ris.lat, ris.lon, c_lat, c_lon)
                    ang_factor = compute_angular_attenuation(
                        ris.lat, ris.lon, ris.azimuth_deg, c_lat, c_lon, ris.beamwidth_deg
                    )
                    if d_ris_cell <= 1.2 and ang_factor > 0.01:
                        donor_info = tower_dict.get(str(ris.serving_tower_id), {})
                        donor_height = donor_info.get("antenna_height_m", 35.0)
                        donor_tx_pwr = donor_info.get("tx_power_dbm", 43.0)

                        cascaded_pl = compute_cascaded_path_loss(
                            d_bs_ris_km=ris.serving_tower_dist_km,
                            d_ris_ue_km=d_ris_cell,
                            freq_mhz=carrier_freq_mhz,
                            n_elements=ris.n_elements,
                            efficiency=ris.efficiency,
                            h_bs=donor_height,
                            h_ris=ris.height_m,
                            h_ue=1.5
                        )
                        p_re_donor = donor_tx_pwr - re_backoff_db
                        p_ris_rx_dbm = p_re_donor + tx_gain_dbi - cascaded_pl - cable_loss_db - (1.0 - ang_factor) * 20.0
                        best_p_ris_mw = max(best_p_ris_mw, 10.0 ** (p_ris_rx_dbm / 10.0))

                if best_p_ris_mw > 0.0:
                    p_direct_mw = 10.0 ** (best_rsrp / 10.0)
                    best_rsrp = 10.0 * math.log10(p_direct_mw + best_p_ris_mw)

            # Classify into mutually exclusive category exactly once
            classification = classify_signal(best_rsrp)
            cat_key = classification["key"]
            category_counts[cat_key] += 1

            rsrp_val = round(float(best_rsrp), 1) if best_rsrp is not None else None
            rsrp_display = f"{rsrp_val} dBm" if rsrp_val is not None else "Unknown (N/A)"
            serving_display = f"Tower #{serving_id} ({serving_op}, {serving_dist} km)" if serving_id != "None" else "No serving tower"

            feature = {
                "type": "Feature",
                "geometry": mapping(clipped_geom),
                "properties": {
                    "cell_id": f"CELL-{i:02d}-{j:02d}",
                    "category": cat_key,
                    "category_label": classification["label"],
                    "category_badge": classification["badge"],
                    "threshold_str": classification["threshold_str"],
                    "rsrp_dbm": rsrp_val,
                    "rsrp_str": rsrp_display,
                    "serving_tower_id": serving_id,
                    "serving_operator": serving_op,
                    "serving_dist_km": serving_dist,
                    "serving_info": serving_display,
                    "color": classification["color"],
                    "fill_color": classification["fill_color"]
                }
            }
            features.append(feature)

    total_cells = len(features)
    unknown_cells = category_counts.get("Unknown", 0)
    valid_cells = total_cells - unknown_cells

    percentages = {}
    for k in ["Strong", "Moderate", "Weak", "Uncovered"]:
        cnt = category_counts.get(k, 0)
        percentages[k] = round((cnt / valid_cells) * 100.0, 1) if valid_cells > 0 else 0.0

    unknown_pct = round((unknown_cells / total_cells) * 100.0, 1) if total_cells > 0 else 0.0

    summary = {
        "total_cells": total_cells,
        "valid_cells": valid_cells,
        "unknown_cells": unknown_cells,
        "counts": category_counts,
        "percentages": percentages,
        "unknown_pct_of_total": unknown_pct
    }

    return {
        "geojson": {
            "type": "FeatureCollection",
            "features": features
        },
        "summary": summary
    }


def compute_grid_diagnostic_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns structured diagnostic summary strings for dashboard KPI display and map legend.
    Unknown cells are reported separately and excluded from the valid percentage denominator.
    """
    counts = summary.get("counts", {})
    pcts = summary.get("percentages", {})
    valid = summary.get("valid_cells", 0)
    total = summary.get("total_cells", 0)
    unknown = summary.get("unknown_cells", 0)
    unknown_pct = summary.get("unknown_pct_of_total", 0.0)

    return {
        "valid_cells_count": valid,
        "total_cells_count": total,
        "unknown_cells_count": unknown,
        "unknown_pct": unknown_pct,
        "strong_count": counts.get("Strong", 0),
        "strong_pct": pcts.get("Strong", 0.0),
        "moderate_count": counts.get("Moderate", 0),
        "moderate_pct": pcts.get("Moderate", 0.0),
        "weak_count": counts.get("Weak", 0),
        "weak_pct": pcts.get("Weak", 0.0),
        "uncovered_count": counts.get("Uncovered", 0),
        "uncovered_pct": pcts.get("Uncovered", 0.0),
    }


def generate_rf_heatmap_data(
    district_name: str,
    towers_df: pd.DataFrame,
    grid_resolution: int = 25,
    metric: str = "RSRP",
    carrier_freq_mhz: float = 1800.0,
    bandwidth_mhz: float = 20.0
) -> List[List[float]]:
    """
    Legacy 2D spatial evaluation grid generator. Preserved for backward compatibility.
    """
    if len(towers_df) == 0:
        return []

    dist_feat = get_district_feature(district_name)
    if dist_feat:
        dist_poly = shape(dist_feat["geometry"])
        minx, miny, maxx, maxy = dist_poly.bounds
    else:
        center, bounds = get_district_bounds_and_center(district_name)
        miny, minx = bounds[0]
        maxy, maxx = bounds[1]
        dist_poly = None

    lats = np.linspace(miny, maxy, grid_resolution)
    lons = np.linspace(minx, maxx, grid_resolution)

    n_subcarriers = int(bandwidth_mhz * 60)
    re_backoff_db = 10.0 * math.log10(max(n_subcarriers, 12))
    tx_gain_dbi = 15.0
    cable_loss_db = 2.0

    tower_lats = towers_df["lat"].values
    tower_lons = towers_df["lon"].values
    tower_pwrs = towers_df["tx_power_dbm"].values
    tower_heights = towers_df["antenna_height_m"].values
    num_towers = len(towers_df)

    heatmap_points = []
    for lat in lats:
        for lon in lons:
            pt = Point(lon, lat)
            if dist_poly is not None and not dist_poly.contains(pt):
                continue

            dists_km = np.zeros(num_towers)
            for i in range(num_towers):
                dists_km[i] = haversine_distance_km(lat, lon, tower_lats[i], tower_lons[i])

            nearby_mask = dists_km < 18.0
            if not np.any(nearby_mask):
                norm_val = 0.05 if metric == "RSRP" else 0.01
                heatmap_points.append([float(lat), float(lon), float(norm_val)])
                continue

            nearby_indices = np.where(nearby_mask)[0]
            rsrps = []
            for idx in nearby_indices:
                d_km = dists_km[idx]
                is_los = (d_km < 1.0)
                pl = three_gpp_rma_path_loss(
                    distance_km=d_km,
                    frequency_ghz=carrier_freq_mhz / 1000.0,
                    hbs=tower_heights[idx],
                    is_los=is_los
                )
                p_re_tx = tower_pwrs[idx] - re_backoff_db
                rsrp = p_re_tx + tx_gain_dbi - pl - cable_loss_db
                rsrps.append(rsrp)

            best_rsrp = max(rsrps)
            norm_val = (best_rsrp - (-125.0)) / ((-70.0) - (-125.0))
            norm_val = min(max(norm_val, 0.05), 1.0)
            heatmap_points.append([round(float(lat), 5), round(float(lon), 5), round(float(norm_val), 3)])

    return heatmap_points
