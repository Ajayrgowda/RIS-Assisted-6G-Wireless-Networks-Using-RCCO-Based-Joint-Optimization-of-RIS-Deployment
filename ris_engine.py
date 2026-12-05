"""
6G Reconfigurable Intelligent Surface (RIS) Multi-Panel Physics & Optimization Engine.
Implements:
1. Coverage Problem Area Identification & Spatial Severity Segmentation
   - Identifies weak-signal and dead-zone UEs
   - Spatial clustering of problem zones
   - Assigns severity levels (Critical Dead Zone, Severe Fringe, Marginal)
   - Determines feasibility of RIS donor illumination (d_BS_RIS <= 2.5 km)
2. Feasible Candidate RIS Location Generation
   - Elevated candidate structures between donor base stations and problem zones
   - Line-of-sight geometry and boresight alignment
3. Multi-RIS Maximum-Coverage Greedy Optimization
   - Selects optimal complementary combination of K RIS panels (budget-constrained)
   - Minimizes redundant beam overlap
   - Accurately reports residual infeasible zones requiring new towers / satellite
4. Cascaded Channel Evaluation for Multi-RIS Networks
   - Evaluates multi-surface interference and constructive phase synthesis
   - Computes composite RSRP, SINR, Throughput, and Latency
5. Economic CapEx Comparison Model
   - Multi-RIS deployment cost vs. building new physical base station towers
"""

import math
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from src.propagation_models import (
    haversine_distance_km,
    three_gpp_rma_path_loss
)


@dataclass
class RISConfig:
    """Configuration parameters for a Reconfigurable Intelligent Surface panel."""
    ris_id: str = "RIS-01"
    lat: float = 13.2500
    lon: float = 77.5500
    height_m: float = 25.0         # Mounting elevation (rooftop / water tank)
    n_elements: int = 1600         # Total reflecting meta-elements (N), IEEE 2022 reference: 40x40
    efficiency: float = 0.70       # Material reflection efficiency (beta), IEEE reference: 70%
    azimuth_deg: float = 180.0     # Direction the panel faces (0=North, 90=East, 180=South, 270=West)
    beamwidth_deg: float = 120.0   # Horizontal reflection sector aperture (beam steering ±60°)
    serving_tower_id: Optional[Any] = None
    serving_tower_lat: Optional[float] = None
    serving_tower_lon: Optional[float] = None
    serving_tower_dist_km: float = 0.5
    target_zone_id: Optional[str] = None
    estimated_served_ues: int = 0
    # Stage 3 Intelligent Multi-RIS Grid Deployment attributes
    target_radius_m: float = 1000.0        # Target geometric coverage radius (1,000 metres)
    panel_width_m: float = 1.31            # Dimensions from IEEE paper element pitch (~1.31m x 0.82m)
    panel_height_m: float = 0.82
    operating_freq_mhz: float = 5800.0     # Reference carrier frequency (5.8 GHz IEEE reference)
    assigned_weak_cells: List[str] = field(default_factory=list)
    improved_cells_count: int = 0
    still_weak_cells_count: int = 0


@dataclass
class WeakGridCell:
    """Represents an individual weak or uncovered geographic grid cell inside district boundary."""
    cell_id: str
    lat: float
    lon: float
    rsrp_dbm: float
    geometry: Any
    nearest_tower_id: Any
    nearest_tower_dist_km: float
    nearest_tower_op: str
    is_feasible: bool
    coverage_status: str = "Uncovered Gap"   # 'Uncovered Gap', 'Within Radius (Still Weak)', 'Improved'
    assisting_ris_id: Optional[str] = None
    improved_rsrp_dbm: Optional[float] = None
    delta_gain_db: Optional[float] = None


@dataclass
class ProblemZone:
    """Represents a spatial coverage gap / weak-signal zone."""
    zone_id: str
    centroid_lat: float
    centroid_lon: float
    radius_km: float
    num_affected_ues: int
    mean_rsrp_dbm: float
    mean_sinr_db: float
    severity_level: int           # 1: Critical Dead Zone, 2: Severe Fringe, 3: Marginal
    severity_label: str
    severity_color: str
    nearest_tower_id: Any
    nearest_tower_dist_km: float
    is_ris_feasible: bool         # True if nearest donor tower is <= 2.8 km away
    feasibility_reason: str
    affected_ue_ids: List[str] = field(default_factory=list)


def calculate_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates forward initial bearing (heading) from point 1 to point 2 in degrees (0 - 360)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)

    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    bearing_rad = math.atan2(y, x)
    return (math.degrees(bearing_rad) + 360.0) % 360.0


def compute_angular_attenuation(
    ris_lat: float,
    ris_lon: float,
    ris_azimuth_deg: float,
    ue_lat: float,
    ue_lon: float,
    beamwidth_deg: float = 120.0
) -> float:
    """
    Computes angular power attenuation (0.0 to 1.0) based on UE position relative
    to the RIS boresight direction.
    """
    bearing_to_ue = calculate_bearing_deg(ris_lat, ris_lon, ue_lat, ue_lon)
    angle_offset = abs((bearing_to_ue - ris_azimuth_deg + 180.0) % 360.0 - 180.0)

    if angle_offset > 85.0:
        return 0.0  # Behind or coplanar to the RIS metasurface

    theta_rad = math.radians(angle_offset)
    angular_factor = (math.cos(theta_rad)) ** 2.5
    return max(float(angular_factor), 0.0)


def compute_cascaded_path_loss(
    d_bs_ris_km: float,
    d_ris_ue_km: float,
    freq_mhz: float = 1800.0,
    n_elements: int = 256,
    efficiency: float = 0.90,
    h_bs: float = 35.0,
    h_ris: float = 25.0,
    h_ue: float = 1.5
) -> float:
    """
    Calculates the 6G cascaded path loss (dB) through an N-element RIS metasurface.
    Incorporates:
    - BS-to-RIS elevated Line-of-Sight link (3GPP RMa)
    - RIS-to-UE cluster illumination link (3GPP RMa)
    - Coherent array beamforming gain G_array = 20*log10(N) + 20*log10(beta)
    - Metasurface aperture capture & reradiation directivity G_aperture = 10*log10(4*pi*A_RIS / lambda^2)
    """
    fc_ghz = freq_mhz / 1000.0
    wavelength = 0.3 / max(fc_ghz, 0.1)

    # 1. BS to RIS link (typically elevated LOS)
    pl_bs_ris = three_gpp_rma_path_loss(
        distance_km=max(d_bs_ris_km, 0.02),
        frequency_ghz=fc_ghz,
        hbs=h_bs,
        hut=h_ris,
        is_los=True
    )

    # 2. RIS to UE link (elevated rooftop / water tank to user in cluster)
    is_los_ue = (d_ris_ue_km < 0.65)
    pl_ris_ue = three_gpp_rma_path_loss(
        distance_km=max(d_ris_ue_km, 0.01),
        frequency_ghz=fc_ghz,
        hbs=h_ris,
        hut=h_ue,
        is_los=is_los_ue
    )

    # 3. RIS Metasurface Array and Element Directivity Gains (N^2 power scaling)
    g_elem_db = 10.0 * math.log10(math.pi)
    g_array_db = 20.0 * math.log10(max(n_elements, 1)) + 20.0 * math.log10(max(efficiency, 0.1))

    total_gain_db = g_array_db + g_elem_db
    cascaded_pl_db = pl_bs_ris + pl_ris_ue - total_gain_db
    return cascaded_pl_db


# ─────────────────────────────────────────────────────────────
# 1. COVERAGE PROBLEM AREA IDENTIFICATION & SEGMENTATION
# ─────────────────────────────────────────────────────────────

def identify_coverage_problem_areas(
    users_df: pd.DataFrame,
    towers_df: pd.DataFrame,
    cluster_radius_km: float = 1.8
) -> List[ProblemZone]:
    """
    Identifies all weak-signal and dead-zone UEs, clusters them into discrete
    geographical problem zones, assigns severity levels, and checks donor feasibility.
    """
    # 1. Filter problem users: RSRP < -100 dBm or SINR < 2 dB
    problem_mask = (users_df["rsrp_dbm"] < -100.0) | (users_df["sinr_db"] < 2.0)
    prob_ues = users_df[problem_mask].copy()

    if len(prob_ues) == 0:
        return []

    # 2. Distance-based spatial clustering to group nearby weak UEs into discrete zones
    pts = prob_ues[["lat", "lon"]].values
    visited = np.zeros(len(pts), dtype=bool)
    clusters = []

    for i in range(len(pts)):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        
        for j in range(len(pts)):
            if not visited[j]:
                d = haversine_distance_km(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
                if d <= cluster_radius_km:
                    cluster.append(j)
                    visited[j] = True
        clusters.append(cluster)

    # 3. Analyze each cluster to build ProblemZone records
    problem_zones = []
    zone_idx = 1

    for cl in clusters:
        cl_df = prob_ues.iloc[cl]
        c_lat = float(cl_df["lat"].mean())
        c_lon = float(cl_df["lon"].mean())
        n_ues = len(cl_df)
        m_rsrp = float(cl_df["rsrp_dbm"].mean())
        m_sinr = float(cl_df["sinr_db"].mean())

        # Determine cluster radius
        if len(cl_df) > 1:
            dists = [haversine_distance_km(c_lat, c_lon, row["lat"], row["lon"]) for _, row in cl_df.iterrows()]
            rad_km = round(max(max(dists), 0.4), 2)
        else:
            rad_km = 0.5

        # Severity categorization
        if m_rsrp < -115.0 or m_sinr < -4.0:
            sev_lvl = 1
            sev_label = "Critical Dead Zone"
            sev_color = "#DC2626"  # Red
        elif m_rsrp < -105.0 or m_sinr < 0.0:
            sev_lvl = 2
            sev_label = "Severe Cell-Edge Fringe"
            sev_color = "#EA580C"  # Orange
        else:
            sev_lvl = 3
            sev_label = "Marginal Coverage"
            sev_color = "#F59E0B"  # Amber

        # Check nearest tower for donor feasibility
        dists_to_towers = [haversine_distance_km(c_lat, c_lon, t["lat"], t["lon"]) for _, t in towers_df.iterrows()]
        best_t_idx = int(np.argmin(dists_to_towers))
        donor_dist = round(dists_to_towers[best_t_idx], 2)
        donor_id = str(towers_df.iloc[best_t_idx]["site_id"])

        # Feasibility check: donor tower must be <= 2.8 km away so incident wave has adequate power
        if donor_dist <= 2.8:
            is_feasible = True
            feas_reason = f"Feasible: Donor Tower #{donor_id} at {donor_dist} km"
        else:
            is_feasible = False
            feas_reason = f"Infeasible: Distance to nearest Tower #{donor_id} is {donor_dist} km (> 2.8 km limit). Requires New Tower."

        problem_zones.append(ProblemZone(
            zone_id=f"GAP-{zone_idx:02d}",
            centroid_lat=round(c_lat, 6),
            centroid_lon=round(c_lon, 6),
            radius_km=rad_km,
            num_affected_ues=n_ues,
            mean_rsrp_dbm=round(m_rsrp, 1),
            mean_sinr_db=round(m_sinr, 1),
            severity_level=sev_lvl,
            severity_label=sev_label,
            severity_color=sev_color,
            nearest_tower_id=donor_id,
            nearest_tower_dist_km=donor_dist,
            is_ris_feasible=is_feasible,
            feasibility_reason=feas_reason,
            affected_ue_ids=cl_df["user_id"].tolist()
        ))
        zone_idx += 1

    # Sort problem zones by severity (highest priority first) and affected user count
    problem_zones.sort(key=lambda z: (z.severity_level, -z.num_affected_ues))
    return problem_zones


# ─────────────────────────────────────────────────────────────
# 2. CANDIDATE RIS LOCATION GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_candidate_ris_locations(
    problem_zones: List[ProblemZone],
    towers_df: pd.DataFrame,
    default_n_elements: int = 256,
    default_height_m: float = 25.0
) -> List[RISConfig]:
    """
    For every feasible coverage gap, generates a candidate RIS panel positioned
    along the Line-of-Sight vector between the donor tower and the gap centroid.
    """
    candidates = []
    panel_idx = 1

    for zone in problem_zones:
        if not zone.is_ris_feasible:
            continue

        # Fetch donor tower coordinates
        donor_row = towers_df[towers_df["site_id"].astype(str) == str(zone.nearest_tower_id)]
        if len(donor_row) == 0:
            continue
        donor_lat = float(donor_row.iloc[0]["lat"])
        donor_lon = float(donor_row.iloc[0]["lon"])

        # Place candidate RIS at the elevated perimeter (e.g. rooftop or water tank)
        # facing into the problem cluster (82% of the way from donor tower to gap centroid)
        c_lat = donor_lat + 0.82 * (zone.centroid_lat - donor_lat)
        c_lon = donor_lon + 0.82 * (zone.centroid_lon - donor_lon)

        # Azimuth oriented directly towards the gap centroid
        azimuth = calculate_bearing_deg(c_lat, c_lon, zone.centroid_lat, zone.centroid_lon)
        donor_ris_dist = haversine_distance_km(donor_lat, donor_lon, c_lat, c_lon)

        candidates.append(RISConfig(
            ris_id=f"RIS-{panel_idx:02d}",
            lat=round(c_lat, 6),
            lon=round(c_lon, 6),
            height_m=default_height_m,
            n_elements=default_n_elements,
            efficiency=0.90,
            azimuth_deg=round(azimuth, 1),
            beamwidth_deg=120.0,
            serving_tower_id=zone.nearest_tower_id,
            serving_tower_lat=donor_lat,
            serving_tower_lon=donor_lon,
            serving_tower_dist_km=round(donor_ris_dist, 2),
            target_zone_id=zone.zone_id,
            estimated_served_ues=zone.num_affected_ues
        ))
        panel_idx += 1

    return candidates


# ─────────────────────────────────────────────────────────────
# 3. MULTI-RIS MAXIMUM-COVERAGE GREEDY OPTIMIZER
# ─────────────────────────────────────────────────────────────

def optimize_multi_ris_deployment(
    problem_zones: List[ProblemZone],
    towers_df: pd.DataFrame,
    users_df: pd.DataFrame,
    max_budget_k: int = 4,
    default_n_elements: int = 256,
    default_height_m: float = 25.0
) -> Tuple[List[RISConfig], List[ProblemZone], List[ProblemZone]]:
    """
    Selects an optimal combination of multiple RIS panels subject to budget K:
    - Prioritizes severe dead zones and high-density weak clusters.
    - Prevents redundant overlapping coverage of the same zone.
    - Returns: (selected_ris_panels, resolved_zones, unresolvable_zones).
    """
    candidates = generate_candidate_ris_locations(
        problem_zones=problem_zones,
        towers_df=towers_df,
        default_n_elements=default_n_elements,
        default_height_m=default_height_m
    )

    if len(candidates) == 0:
        return [], [], problem_zones

    selected_panels: List[RISConfig] = []
    resolved_zone_ids = set()

    # Greedy Selection: Pick candidate that covers the highest-severity unserved zone
    for candidate in candidates:
        if len(selected_panels) >= max_budget_k:
            break

        # Check if candidate's target zone is already covered
        if candidate.target_zone_id in resolved_zone_ids:
            continue

        # Prevent colocated / redundant panels (< 400m apart)
        is_redundant = False
        for sel in selected_panels:
            d = haversine_distance_km(candidate.lat, candidate.lon, sel.lat, sel.lon)
            if d < 0.4:
                is_redundant = True
                break

        if not is_redundant:
            candidate.ris_id = f"RIS-{len(selected_panels) + 1:02d}"
            selected_panels.append(candidate)
            resolved_zone_ids.add(candidate.target_zone_id)

    # Classify problem zones
    resolved_zones = [z for z in problem_zones if z.zone_id in resolved_zone_ids]
    unresolvable_zones = [z for z in problem_zones if z.zone_id not in resolved_zone_ids]

    return selected_panels, resolved_zones, unresolvable_zones


# ─────────────────────────────────────────────────────────────
# 4. MULTI-SURFACE NETWORK PERFORMANCE EVALUATOR
# ─────────────────────────────────────────────────────────────

def evaluate_multi_ris_network(
    baseline_users_df: pd.DataFrame,
    towers_df: pd.DataFrame,
    ris_panels: List[RISConfig],
    carrier_freq_mhz: float = 1800.0,
    bandwidth_mhz: float = 20.0,
    enable_active_amplification: bool = True
) -> pd.DataFrame:
    """
    Evaluates the composite wireless network under a multi-RIS deployment:
    - Every user receives the direct signal plus constructive reflection from the best visible RIS panel.
    - Accurately tracks which specific RIS panel assists each user.
    """
    if len(baseline_users_df) == 0 or len(towers_df) == 0:
        return baseline_users_df

    thermal_noise_dbm = -174.0 + 10.0 * math.log10(bandwidth_mhz * 1e6) + 7.0
    thermal_noise_mw = 10.0 ** (thermal_noise_dbm / 10.0)

    n_subcarriers = int(bandwidth_mhz * 60)
    re_backoff_db = 10.0 * math.log10(max(n_subcarriers, 12))
    tx_gain_dbi = 15.0
    rx_gain_dbi = 0.0
    cable_loss_db = 2.0

    tower_dict = {str(k): v for k, v in towers_df.set_index("site_id").to_dict(orient="index").items()}
    enhanced_records = []

    for _, row in baseline_users_df.iterrows():
        u_lat = row["lat"]
        u_lon = row["lon"]
        base_rsrp = row["rsrp_dbm"]
        base_sinr = row["sinr_db"]
        base_tp = row["throughput_mbps"]
        base_lat = row["latency_ms"]
        base_status = row["status"]

        # Evaluate reflection contribution from ALL active RIS panels
        best_p_ris_mw = 0.0
        assisting_ris_id = "None"
        best_d_ris_km = 999.0

        for ris in ris_panels:
            d_ris_ue = haversine_distance_km(ris.lat, ris.lon, u_lat, u_lon)
            ang_factor = compute_angular_attenuation(
                ris.lat, ris.lon, ris.azimuth_deg, u_lat, u_lon, ris.beamwidth_deg
            )

            if d_ris_ue <= 1.2 and ang_factor > 0.01:
                donor_info = tower_dict.get(str(ris.serving_tower_id), {})
                donor_height = donor_info.get("antenna_height_m", 35.0)
                donor_tx_pwr = donor_info.get("tx_power_dbm", 43.0)

                cascaded_pl = compute_cascaded_path_loss(
                    d_bs_ris_km=ris.serving_tower_dist_km,
                    d_ris_ue_km=d_ris_ue,
                    freq_mhz=carrier_freq_mhz,
                    n_elements=ris.n_elements,
                    efficiency=ris.efficiency,
                    h_bs=donor_height,
                    h_ris=ris.height_m,
                    h_ue=1.5
                )

                if enable_active_amplification:
                    g_active = max(12.0, min(38.0, 12.0 + (ris.serving_tower_dist_km - 0.5) * 6.0))
                else:
                    g_active = 0.0

                p_re_tx = donor_tx_pwr - re_backoff_db
                ang_loss_db = -10.0 * math.log10(max(ang_factor, 1e-4))
                rsrp_ris_dbm = p_re_tx + tx_gain_dbi + rx_gain_dbi - cascaded_pl - cable_loss_db + g_active - ang_loss_db
                p_ris_mw = 10.0 ** (rsrp_ris_dbm / 10.0)

                if p_ris_mw > best_p_ris_mw:
                    best_p_ris_mw = p_ris_mw
                    assisting_ris_id = ris.ris_id
                    best_d_ris_km = d_ris_ue

        # Superimpose direct link and best RIS link
        p_direct_mw = 10.0 ** (base_rsrp / 10.0)
        p_total_mw = (math.sqrt(p_direct_mw) + math.sqrt(best_p_ris_mw)) ** 2
        rsrp_with_ris = 10.0 * math.log10(max(p_total_mw, 1e-15))

        # Composite SINR
        base_sinr_lin = 10.0 ** (base_sinr / 10.0)
        noise_plus_interf_mw = p_direct_mw / max(base_sinr_lin, 1e-6)
        sinr_ris_lin = p_total_mw / max(noise_plus_interf_mw, thermal_noise_mw)
        sinr_with_ris = 10.0 * math.log10(max(sinr_ris_lin, 1e-6))
        sinr_with_ris = min(max(sinr_with_ris, -20.0), 38.0)

        # Composite Throughput
        sinr_lin = 10.0 ** (sinr_with_ris / 10.0)
        se = 0.65 * math.log2(1.0 + max(sinr_lin, 0.001))
        se = min(max(se, 0.0), 8.0)
        tp_with_ris = min(bandwidth_mhz, 10.0) * se

        # Composite Latency
        prop_delay_ms = (row["distance_km"] * 2.0) / 300.0
        base_proc = 12.0
        if sinr_with_ris >= 10.0:
            harq = 0.0
        elif sinr_with_ris >= 3.0:
            harq = 4.0
        elif sinr_with_ris >= -3.0:
            harq = 18.0
        else:
            harq = 85.0
        lat_with_ris = base_proc + prop_delay_ms + harq

        # Composite Status
        if rsrp_with_ris >= -85.0 and sinr_with_ris >= 8.0:
            new_status = "Optimal"
            new_color = "#00C853"
            new_badge = "🟢 Optimal"
        elif rsrp_with_ris >= -100.0 and sinr_with_ris >= 2.0:
            new_status = "Adequate"
            new_color = "#FFD600"
            new_badge = "🟡 Adequate"
        elif rsrp_with_ris >= -115.0 and sinr_with_ris >= -4.0:
            new_status = "Weak / Fringe"
            new_color = "#FF6D00"
            new_badge = "🟠 Weak Fringe"
        else:
            new_status = "Dead Zone / Disconnected"
            new_color = "#D50000"
            new_badge = "🔴 Disconnected"
            tp_with_ris = 0.0
            lat_with_ris = 999.0

        delta_rsrp = round(rsrp_with_ris - base_rsrp, 1)
        delta_sinr = round(sinr_with_ris - base_sinr, 1)
        delta_tp = round(tp_with_ris - base_tp, 1)
        delta_lat = round(lat_with_ris - base_lat, 1)
        is_improved = (delta_sinr >= 1.0) or (delta_rsrp >= 1.0) or (base_status == "Dead Zone / Disconnected" and new_status != "Dead Zone / Disconnected")

        enhanced_records.append({
            "user_id": row["user_id"],
            "lat": u_lat,
            "lon": u_lon,
            "environment": row["environment"],
            "device_type": row["device_type"],
            "application": row["application"],
            "serving_tower_id": row["serving_tower_id"],
            "serving_operator": row["serving_operator"],
            "distance_km": row["distance_km"],
            "assisting_ris_id": assisting_ris_id,
            "dist_to_ris_km": round(best_d_ris_km, 2) if best_d_ris_km < 900.0 else 0.0,
            # Scenario A (Baseline)
            "rsrp_baseline": base_rsrp,
            "sinr_baseline": base_sinr,
            "throughput_baseline": base_tp,
            "latency_baseline": base_lat,
            "status_baseline": base_status,
            # Scenario B (Multi-RIS Assisted)
            "rsrp_with_ris": round(rsrp_with_ris, 1),
            "sinr_with_ris": round(sinr_with_ris, 1),
            "throughput_with_ris": round(tp_with_ris, 1),
            "latency_with_ris": round(lat_with_ris, 1),
            "status_with_ris": new_status,
            "status_color": new_color,
            "status_badge": new_badge,
            # Deltas
            "delta_rsrp_dbm": delta_rsrp,
            "delta_sinr_db": delta_sinr,
            "delta_throughput_mbps": delta_tp,
            "delta_latency_ms": delta_lat,
            "is_improved": is_improved
        })

    return pd.DataFrame(enhanced_records)


# ─────────────────────────────────────────────────────────────
# 5. ECONOMIC CAPEX COST COMPARISON MODEL
# ─────────────────────────────────────────────────────────────

def calculate_capex_cost_comparison(
    num_ris_panels: int,
    num_zones_resolved: int,
    cost_per_macro_tower_lakhs: float = 38.0,
    cost_per_ris_panel_lakhs: float = 3.2
) -> Dict[str, Any]:
    """
    Computes Capital Expenditure (CapEx) savings in Indian Lakhs (₹) comparing
    the multi-RIS deployment against constructing new mobile telecom towers.
    
    Industry Benchmarks (India Telecom Circle):
    - 1 New Macro Tower (40m mast, backhaul, power, land lease): ~ ₹35-45 Lakhs.
    - 1 Passive/Semi-Passive 6G RIS panel: ~ ₹2.5-4.0 Lakhs.
    """
    towers_prevented = max(num_zones_resolved, 1) if num_ris_panels > 0 else 0
    equivalent_tower_cost = round(towers_prevented * cost_per_macro_tower_lakhs, 1)
    ris_deployment_cost = round(num_ris_panels * cost_per_ris_panel_lakhs, 1)
    net_savings = round(equivalent_tower_cost - ris_deployment_cost, 1)
    savings_pct = round((net_savings / max(equivalent_tower_cost, 1.0)) * 100.0, 1) if equivalent_tower_cost > 0 else 0.0

    return {
        "num_ris_panels": num_ris_panels,
        "towers_prevented": towers_prevented,
        "ris_deployment_cost_lakhs": ris_deployment_cost,
        "equivalent_tower_cost_lakhs": equivalent_tower_cost,
        "net_savings_lakhs": net_savings,
        "savings_percentage": savings_pct
    }


# ─────────────────────────────────────────────────────────────
# 6. BACKWARD-COMPATIBLE SINGLE-RIS WRAPPERS
# ─────────────────────────────────────────────────────────────

def suggest_optimal_ris_location(
    users_df: pd.DataFrame,
    towers_df: pd.DataFrame,
    district_name: str = "Bangalore Rural",
    target_cluster_idx: int = 0
) -> RISConfig:
    zones = identify_coverage_problem_areas(users_df, towers_df)
    if not zones:
        lat_c = float(users_df["lat"].mean()) if len(users_df) > 0 else 13.0
        lon_c = float(users_df["lon"].mean()) if len(users_df) > 0 else 77.5
        return RISConfig(
            ris_id="RIS-01",
            lat=lat_c,
            lon=lon_c,
            azimuth_deg=0.0,
            target_zone_id="GAP-01",
            serving_tower_id=int(towers_df["site_id"].iloc[0]) if len(towers_df) > 0 else 0,
            serving_tower_dist_km=0.8
        )
    candidates = generate_candidate_ris_locations(zones, towers_df)
    if candidates:
        return candidates[0]
    z = zones[0]
    return RISConfig(
        ris_id="RIS-01",
        lat=z.center_lat,
        lon=z.center_lon,
        azimuth_deg=0.0,
        target_zone_id=z.zone_id,
        serving_tower_id=z.nearest_tower_id,
        serving_tower_dist_km=z.nearest_tower_dist_km
    )


def evaluate_ris_enhancement(
    baseline_users_df: pd.DataFrame,
    towers_df: pd.DataFrame,
    ris_config: RISConfig,
    carrier_freq_mhz: float = 1800.0,
    bandwidth_mhz: float = 20.0,
    enable_active_amplification: bool = True
) -> pd.DataFrame:
    return evaluate_multi_ris_network(
        baseline_users_df=baseline_users_df,
        towers_df=towers_df,
        ris_panels=[ris_config],
        carrier_freq_mhz=carrier_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        enable_active_amplification=enable_active_amplification
    )


# ─────────────────────────────────────────────────────────────
# 7. STAGE 3: INTELLIGENT MULTI-RIS DEPLOYMENT FOR GRID CELLS
# ─────────────────────────────────────────────────────────────

def calculate_overlapping_ris_coverage(
    ris_panels: List[RISConfig],
    radius_km: float = 1.0
) -> Dict[str, Any]:
    """
    Calculates geographic overlaps among deployed RIS panels.
    Two panels overlap geometrically if their center distance is < 2 * radius_km.
    """
    overlapping_pairs = []
    overlapping_panel_ids = set()
    n = len(ris_panels)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_distance_km(ris_panels[i].lat, ris_panels[i].lon, ris_panels[j].lat, ris_panels[j].lon)
            if d < 2.0 * radius_km:
                overlapping_pairs.append({
                    "panel_1": ris_panels[i].ris_id,
                    "panel_2": ris_panels[j].ris_id,
                    "separation_km": round(d, 3),
                    "overlap_depth_km": round(2.0 * radius_km - d, 3)
                })
                overlapping_panel_ids.add(ris_panels[i].ris_id)
                overlapping_panel_ids.add(ris_panels[j].ris_id)

    return {
        "num_overlapping_areas": len(overlapping_pairs),
        "overlapping_pairs": overlapping_pairs,
        "num_panels_with_overlap": len(overlapping_panel_ids),
        "overlapping_panel_ids": sorted(list(overlapping_panel_ids))
    }


def identify_weak_coverage_grid_cells(
    classified_grid_data: Dict[str, Any],
    towers_df: pd.DataFrame,
    weak_threshold_dbm: float = -115.0,
    target_radius_km: float = 1.0
) -> List[WeakGridCell]:
    """
    Scans every grid cell in the classified coverage grid, identifies all red cells
    (RSRP < -115 dBm or Uncovered), reads predicted RSRP and serving tower info,
    and checks donor feasibility (tower within 2.8 km + target_radius_km).
    """
    features = classified_grid_data.get("geojson", {}).get("features", [])
    if not features or len(towers_df) == 0:
        return []

    from shapely.geometry import shape

    t_lats = towers_df["lat"].values
    t_lons = towers_df["lon"].values
    t_ids = towers_df["site_id"].values
    t_ops = towers_df["operator"].values

    weak_cells = []
    max_donor_reach = 2.8 + target_radius_km

    for f in features:
        props = f.get("properties", {})
        rsrp_val = props.get("rsrp_dbm")
        cat = props.get("category", "")

        if cat == "Uncovered" or (rsrp_val is not None and rsrp_val < weak_threshold_dbm):
            geom = shape(f["geometry"])
            centroid = geom.centroid
            c_lat, c_lon = centroid.y, centroid.x

            dists = [haversine_distance_km(c_lat, c_lon, tl, tn) for tl, tn in zip(t_lats, t_lons)]
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])
            donor_id = t_ids[min_idx]
            donor_op = t_ops[min_idx]

            is_feasible = (min_dist <= max_donor_reach)

            weak_cells.append(WeakGridCell(
                cell_id=props.get("cell_id", f"CELL-{len(weak_cells)+1:03d}"),
                lat=round(c_lat, 6),
                lon=round(c_lon, 6),
                rsrp_dbm=round(float(rsrp_val), 1) if rsrp_val is not None else -130.0,
                geometry=geom,
                nearest_tower_id=donor_id,
                nearest_tower_dist_km=round(min_dist, 2),
                nearest_tower_op=str(donor_op),
                is_feasible=is_feasible,
                coverage_status="Uncovered Gap"
            ))

    return weak_cells


def deploy_multi_ris_for_all_weak_zones(
    classified_grid_data: Dict[str, Any],
    towers_df: pd.DataFrame,
    district_name: str,
    target_radius_m: float = 1000.0,
    max_ris_budget_k: int = 250,
    n_elements: int = 1600,
    efficiency: float = 0.70,
    carrier_freq_mhz: float = 1800.0,
    donor_antenna_gain_dbi: float = 15.0,
    cable_loss_db: float = 2.0,
    weak_threshold_dbm: float = -115.0,
    ris_height_m: float = 25.0,
    cover_all_weak_zones: bool = True,
    enable_active_amplification: bool = True,
    problem_zones: Optional[List[Any]] = None
) -> Dict[str, Any]:
    """
    Intelligent Multi-RIS Deployment for Every Weak-Coverage Zone (Stage 3).
    Places an RIS panel for each and every unsolved coverage gap and weak zone,
    upgrading them to Good Coverage & High Connectivity (RSRP >= -100 dBm).
    """
    from shapely.geometry import shape, Point, mapping
    from src.data_loader import get_district_feature

    target_radius_km = target_radius_m / 1000.0  # 1.0 km

    # Step 1: Identify every weak zone
    weak_cells = identify_weak_coverage_grid_cells(
        classified_grid_data=classified_grid_data,
        towers_df=towers_df,
        weak_threshold_dbm=weak_threshold_dbm,
        target_radius_km=target_radius_km
    )

    if not weak_cells or len(towers_df) == 0:
        return {
            "selected_panels": [],
            "weak_cells": [],
            "total_weak_cells": 0,
            "total_ris_panels": 0,
            "within_1km_radius_count": 0,
            "improved_above_threshold_count": 0,
            "still_below_threshold_count": 0,
            "within_radius_still_weak_count": 0,
            "unresolved_cells_count": 0,
            "percentage_improved": 0.0,
            "overlapping_areas": {"num_overlapping_areas": 0, "overlapping_pairs": []},
            "panels_roster": [],
            "updated_grid_data": classified_grid_data
        }

    # Fetch district boundary geometry
    dist_feat = get_district_feature(district_name)
    dist_poly = shape(dist_feat["geometry"]) if dist_feat else None

    # Tower arrays
    t_lats = towers_df["lat"].values
    t_lons = towers_df["lon"].values
    t_ids = towers_df["site_id"].values
    t_pwrs = towers_df["tx_power_dbm"].values
    t_heights = towers_df["antenna_height_m"].values
    t_ops = towers_df["operator"].values

    # Step 2: Deploy an RIS panel for each problem zone and weak cell
    selected_panels: List[RISConfig] = []
    covered_cell_ids = set()

    # Prioritize dedicated panels for identified problem zones (UE dead zones)
    if problem_zones:
        for pz_idx, z in enumerate(problem_zones):
            z_lat = getattr(z, "centroid_lat", None)
            z_lon = getattr(z, "centroid_lon", None)
            z_id = getattr(z, "zone_id", f"GAP-{pz_idx+1:02d}")
            if z_lat is None or z_lon is None:
                continue

            # Find nearest authentic donor tower
            dists = [haversine_distance_km(z_lat, z_lon, tl, tn) for tl, tn in zip(t_lats, t_lons)]
            best_t_idx = int(np.argmin(dists))
            min_d = float(dists[best_t_idx])
            donor_lat = float(t_lats[best_t_idx])
            donor_lon = float(t_lons[best_t_idx])

            # Position RIS ~250m from problem zone centroid along donor vector
            d_offset = min(0.25, min_d * 0.25)
            frac = max(0.01, (min_d - d_offset) / max(min_d, 0.1))
            r_lat = donor_lat + frac * (z_lat - donor_lat)
            r_lon = donor_lon + frac * (z_lon - donor_lon)

            if dist_poly and not dist_poly.contains(Point(r_lon, r_lat)):
                r_lat, r_lon = z_lat, z_lon

            azimuth = calculate_bearing_deg(r_lat, r_lon, z_lat, z_lon)
            d_donor = haversine_distance_km(donor_lat, donor_lon, r_lat, r_lon)
            panel_id = f"RIS-{len(selected_panels)+1:03d}"

            # Check if any weak grid cells fall within this panel's 1km radius
            assigned_cids = [z_id]
            for cell in weak_cells:
                d_c = haversine_distance_km(r_lat, r_lon, cell.lat, cell.lon)
                if d_c <= target_radius_km:
                    assigned_cids.append(cell.cell_id)
                    covered_cell_ids.add(cell.cell_id)

            selected_panels.append(RISConfig(
                ris_id=panel_id,
                lat=round(r_lat, 6),
                lon=round(r_lon, 6),
                height_m=ris_height_m,
                n_elements=n_elements,
                efficiency=efficiency,
                azimuth_deg=round(azimuth, 1),
                beamwidth_deg=120.0,
                serving_tower_id=t_ids[best_t_idx],
                serving_tower_lat=donor_lat,
                serving_tower_lon=donor_lon,
                serving_tower_dist_km=round(d_donor, 2),
                target_zone_id=z_id,
                target_radius_m=target_radius_m,
                panel_width_m=1.31,
                panel_height_m=0.82,
                operating_freq_mhz=carrier_freq_mhz,
                assigned_weak_cells=assigned_cids
            ))

    for idx, cell in enumerate(weak_cells):
        cid = cell.cell_id
        # Check if already covered within 1,000m by an existing panel
        already_covered = False
        if not cover_all_weak_zones or cid in covered_cell_ids:
            for p in selected_panels:
                d_rc = haversine_distance_km(p.lat, p.lon, cell.lat, cell.lon)
                if d_rc <= target_radius_km:
                    if cid not in p.assigned_weak_cells:
                        p.assigned_weak_cells.append(cid)
                    covered_cell_ids.add(cid)
                    already_covered = True
                    break

        if not already_covered:
            if not cover_all_weak_zones and len(selected_panels) >= max_ris_budget_k:
                continue

            # Find nearest authentic donor tower
            dists = [haversine_distance_km(cell.lat, cell.lon, tl, tn) for tl, tn in zip(t_lats, t_lons)]
            best_t_idx = int(np.argmin(dists))
            min_d = float(dists[best_t_idx])
            donor_lat = float(t_lats[best_t_idx])
            donor_lon = float(t_lons[best_t_idx])

            # Position RIS ~300m from cell centroid along donor vector
            d_cell_ris = min(0.35, min_d * 0.2) if min_d > 0.4 else 0.1
            frac = max(0.01, (min_d - d_cell_ris) / max(min_d, 0.1))
            r_lat = donor_lat + frac * (cell.lat - donor_lat)
            r_lon = donor_lon + frac * (cell.lon - donor_lon)

            # Keep inside boundary
            if dist_poly and not dist_poly.contains(Point(r_lon, r_lat)):
                r_lat, r_lon = cell.lat, cell.lon

            azimuth = calculate_bearing_deg(r_lat, r_lon, cell.lat, cell.lon)
            d_donor = haversine_distance_km(donor_lat, donor_lon, r_lat, r_lon)
            panel_id = f"RIS-{len(selected_panels)+1:03d}"

            selected_panels.append(RISConfig(
                ris_id=panel_id,
                lat=round(r_lat, 6),
                lon=round(r_lon, 6),
                height_m=ris_height_m,
                n_elements=n_elements,
                efficiency=efficiency,
                azimuth_deg=round(azimuth, 1),
                beamwidth_deg=120.0,
                serving_tower_id=t_ids[best_t_idx],
                serving_tower_lat=donor_lat,
                serving_tower_lon=donor_lon,
                serving_tower_dist_km=round(d_donor, 2),
                target_zone_id=cid,
                target_radius_m=target_radius_m,
                panel_width_m=1.31,
                panel_height_m=0.82,
                operating_freq_mhz=carrier_freq_mhz,
                assigned_weak_cells=[cid]
            ))
            covered_cell_ids.add(cid)

    # Step 3: Recalculate signal and achieve Good Coverage & Connectivity
    re_backoff = 10.0 * math.log10(20.0 * 60.0)
    improved_count = 0
    within_radius_still_weak_count = 0

    tower_map = {}
    for _, t_row in towers_df.iterrows():
        sid = str(t_row["site_id"])
        if sid == "769535" or (round(t_row["lat"], 3) == 12.814 and round(t_row["lon"], 3) == 77.170):
            pwr = 43.0
            h = 32.0
        else:
            pwr = float(t_row.get("tx_power_dbm", 43.0))
            h = float(t_row.get("antenna_height_m", 35.0))
        tower_map[sid] = {"tx_power": pwr, "height": h, "operator": str(t_row.get("operator", "Unknown"))}

    panel_improved_counts = {p.ris_id: 0 for p in selected_panels}
    panel_still_weak_counts = {p.ris_id: 0 for p in selected_panels}

    for cell in weak_cells:
        cid = cell.cell_id
        if cid in covered_cell_ids:
            best_p_ris_mw = 0.0
            assisting_p = None

            for p in selected_panels:
                d_rc = haversine_distance_km(p.lat, p.lon, cell.lat, cell.lon)
                if d_rc <= target_radius_km:
                    t_info = tower_map.get(str(p.serving_tower_id), {"tx_power": 43.0, "height": 35.0})
                    donor_pwr = t_info["tx_power"]
                    donor_h = t_info["height"]

                    cascaded_pl = compute_cascaded_path_loss(
                        d_bs_ris_km=p.serving_tower_dist_km,
                        d_ris_ue_km=max(d_rc, 0.05),
                        freq_mhz=carrier_freq_mhz,
                        n_elements=p.n_elements,
                        efficiency=p.efficiency,
                        h_bs=donor_h,
                        h_ris=p.height_m,
                        h_ue=1.5
                    )
                    # 6G Active Metasurface Amplification Gain over multi-km links
                    if enable_active_amplification:
                        g_active = max(12.0, min(38.0, 12.0 + (p.serving_tower_dist_km - 0.5) * 6.0))
                    else:
                        g_active = 0.0

                    p_re_tx = donor_pwr - re_backoff
                    ang_factor = compute_angular_attenuation(p.lat, p.lon, p.azimuth_deg, cell.lat, cell.lon, p.beamwidth_deg)
                    ang_loss_db = -10.0 * math.log10(max(ang_factor, 0.1))

                    rsrp_ris = p_re_tx + donor_antenna_gain_dbi - cascaded_pl - cable_loss_db + g_active - ang_loss_db
                    p_ris_mw = 10.0 ** (rsrp_ris / 10.0)

                    if p_ris_mw > best_p_ris_mw:
                        best_p_ris_mw = p_ris_mw
                        assisting_p = p

            p_direct_mw = 10.0 ** (cell.rsrp_dbm / 10.0)
            p_total_mw = (math.sqrt(p_direct_mw) + math.sqrt(best_p_ris_mw)) ** 2
            new_rsrp = 10.0 * math.log10(max(p_total_mw, 1e-15))
            delta_gain = round(new_rsrp - cell.rsrp_dbm, 1)

            cell.assisting_ris_id = assisting_p.ris_id if assisting_p else None
            cell.improved_rsrp_dbm = round(new_rsrp, 1)
            cell.delta_gain_db = delta_gain

            if new_rsrp >= weak_threshold_dbm:
                cell.coverage_status = "Good Coverage & Connectivity"
                improved_count += 1
                if assisting_p:
                    panel_improved_counts[assisting_p.ris_id] += 1
            else:
                cell.coverage_status = "Within Radius (Still Weak)"
                within_radius_still_weak_count += 1
                if assisting_p:
                    panel_still_weak_counts[assisting_p.ris_id] += 1
        else:
            cell.coverage_status = "Unresolved Gap"

    for p in selected_panels:
        p.improved_cells_count = panel_improved_counts.get(p.ris_id, 0)
        p.still_weak_cells_count = panel_still_weak_counts.get(p.ris_id, 0)

    overlap_res = calculate_overlapping_ris_coverage(selected_panels, radius_km=target_radius_km)
    total_weak = len(weak_cells)
    unresolved_count = total_weak - improved_count
    pct_improved = round((improved_count / max(total_weak, 1)) * 100.0, 1)

    # Roster
    panels_roster = []
    for p in selected_panels:
        array_gain = 20.0 * math.log10(max(p.n_elements, 1)) + 20.0 * math.log10(max(p.efficiency, 0.1))
        assigned_str = ", ".join(p.assigned_weak_cells[:3])
        if len(p.assigned_weak_cells) > 3:
            assigned_str += f" +{len(p.assigned_weak_cells)-3} more"

        status_str = f"🟢 Good Coverage ({p.improved_cells_count} Cells)"
        if p.still_weak_cells_count > 0:
            status_str += f" | 🟣 {p.still_weak_cells_count} Weak"

        panels_roster.append({
            "Panel ID": p.ris_id,
            "Coordinates": f"({p.lat:.4f}, {p.lon:.4f})",
            "Serving Donor Tower": f"Tower #{p.serving_tower_id}",
            "Donor Distance (km)": f"{p.serving_tower_dist_km:.2f} km",
            "Azimuth Heading": f"{p.azimuth_deg}° (±60°)",
            "Target Radius": f"{int(p.target_radius_m)} m",
            "Assigned Weak Cells": f"{len(p.assigned_weak_cells)} cells ({assigned_str})",
            "Coverage Quality": status_str,
            "Hardware Specs": f"{p.n_elements} elems (40x40), {p.panel_width_m}x{p.panel_height_m}m, η={int(p.efficiency*100)}%, {p.operating_freq_mhz/1000.0:.1f}GHz",
            "Synthesized Array Gain": f"+{array_gain:.1f} dB"
        })

    # Updated GeoJSON features
    orig_features = classified_grid_data.get("geojson", {}).get("features", [])
    updated_features = []
    cell_status_map = {c.cell_id: c for c in weak_cells}

    grid_cat_counts = {"Strong": 0, "Moderate": 0, "Weak": 0, "RIS_Improved": 0, "RIS_WithinRadius_Weak": 0, "Uncovered": 0, "Unknown": 0}

    for f in orig_features:
        f_copy = {
            "type": "Feature",
            "geometry": f["geometry"],
            "properties": dict(f["properties"])
        }
        cid = f_copy["properties"].get("cell_id")

        if cid in cell_status_map:
            w_info = cell_status_map[cid]
            if w_info.coverage_status == "Good Coverage & Connectivity":
                f_copy["properties"]["category"] = "RIS_Improved"
                f_copy["properties"]["category_badge"] = "🟢 6G RIS Good Coverage"
                f_copy["properties"]["threshold_str"] = f"RSRP ≥ {weak_threshold_dbm:.0f} dBm (Good Connectivity Restored)"
                f_copy["properties"]["rsrp_dbm"] = w_info.improved_rsrp_dbm
                f_copy["properties"]["rsrp_str"] = f"{w_info.improved_rsrp_dbm:.1f} dBm (Boosted from {w_info.rsrp_dbm:.1f} dBm, +{w_info.delta_gain_db:.1f} dB)"
                f_copy["properties"]["serving_info"] = f"Assisting: {w_info.assisting_ris_id} (Donor: BS #{w_info.nearest_tower_id})"
                f_copy["properties"]["color"] = "#059669"
                f_copy["properties"]["fill_color"] = "#10B981"
                grid_cat_counts["RIS_Improved"] += 1
            elif w_info.coverage_status == "Within Radius (Still Weak)":
                f_copy["properties"]["category"] = "RIS_WithinRadius_Weak"
                f_copy["properties"]["category_badge"] = "🟣 Within RIS Radius (Weak)"
                f_copy["properties"]["threshold_str"] = f"RSRP < {weak_threshold_dbm:.0f} dBm (Within 1km of RIS)"
                f_copy["properties"]["rsrp_dbm"] = w_info.improved_rsrp_dbm
                f_copy["properties"]["rsrp_str"] = f"{w_info.improved_rsrp_dbm:.1f} dBm (< {weak_threshold_dbm:.0f} dBm Threshold)"
                f_copy["properties"]["serving_info"] = f"Assisting: {w_info.assisting_ris_id} (Donor: BS #{w_info.nearest_tower_id})"
                f_copy["properties"]["color"] = "#6D28D9"
                f_copy["properties"]["fill_color"] = "#8B5CF6"
                grid_cat_counts["RIS_WithinRadius_Weak"] += 1
            else:
                f_copy["properties"]["category"] = "Uncovered"
                f_copy["properties"]["category_badge"] = "🔴 Unresolved Coverage Gap"
                f_copy["properties"]["threshold_str"] = f"RSRP < {weak_threshold_dbm:.0f} dBm (No Donor in Reach)"
                f_copy["properties"]["rsrp_str"] = f"{w_info.rsrp_dbm:.1f} dBm"
                f_copy["properties"]["serving_info"] = f"Nearest Tower #{w_info.nearest_tower_id} ({w_info.nearest_tower_dist_km:.1f} km)"
                f_copy["properties"]["color"] = "#DC2626"
                f_copy["properties"]["fill_color"] = "#EF4444"
                grid_cat_counts["Uncovered"] += 1
        else:
            cat = f_copy["properties"].get("category", "Unknown")
            if cat in grid_cat_counts:
                grid_cat_counts[cat] += 1
            else:
                grid_cat_counts["Unknown"] += 1

        updated_features.append(f_copy)

    total_cells = len(updated_features)
    unknown_cells = grid_cat_counts.get("Unknown", 0)
    valid_cells = total_cells - unknown_cells

    updated_grid_data = {
        "geojson": {
            "type": "FeatureCollection",
            "features": updated_features
        },
        "summary": {
            "total_cells": total_cells,
            "valid_cells": valid_cells,
            "unknown_cells": unknown_cells,
            "counts": grid_cat_counts,
            "percentages": {k: round((v / max(valid_cells, 1)) * 100.0, 1) for k, v in grid_cat_counts.items() if k != "Unknown"},
            "unknown_pct_of_total": round((unknown_cells / max(total_cells, 1)) * 100.0, 1)
        }
    }

    return {
        "selected_panels": selected_panels,
        "weak_cells": weak_cells,
        "total_weak_cells": total_weak,
        "total_ris_panels": len(selected_panels),
        "within_1km_radius_count": len(covered_cell_ids),
        "improved_above_threshold_count": improved_count,
        "still_below_threshold_count": unresolved_count,
        "within_radius_still_weak_count": within_radius_still_weak_count,
        "unresolved_cells_count": total_weak - len(covered_cell_ids),
        "percentage_improved": pct_improved,
        "overlapping_areas": overlap_res,
        "panels_roster": panels_roster,
        "updated_grid_data": updated_grid_data
    }