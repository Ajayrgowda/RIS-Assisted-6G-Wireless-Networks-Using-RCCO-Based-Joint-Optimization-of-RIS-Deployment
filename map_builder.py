"""
Interactive Folium Map Builder for Rural Karnataka Digital Twin.
Renders:
1. Multi-layer Basemaps (OpenStreetMap, Esri Satellite, CartoDB Positron)
2. Administrative District & Village boundaries (GeoJSON)
3. Authentic Mobile Network Towers color-coded by operator (Jio, Airtel, Vi, BSNL)
4. Non-Overlapping Mutually Exclusive RSRP Coverage Grid (Strong, Moderate, Weak, Very Weak, Unknown)
5. Simulated User Equipment (UEs) color-coded by live SINR / QoS status
6. 2D Spatial RF Heatmaps for RSRP & SINR (Optional)
7. [Stage 3 Multi-RIS] Intelligent Multi-Panel RIS Deployment (Panels, Reflection Cones & Donor Links)
8. [Stage 3 Multi-RIS] Spatial Coverage Gap Zones & Severity Overlays
9. [Stage 3 Multi-RIS] Visual Highlighting of Users & Regions Improved by Multi-RIS Network
10. Comprehensive Legend, Layer Controls, and Mutually Exclusive Signal Summary
"""

import math
import numpy as np
import folium
from folium import plugins
import pandas as pd
from typing import Dict, Any, Optional, List
from src.propagation_models import (
    compute_coverage_radius_km,
    SIGNAL_THRESHOLDS
)
from src.data_loader import (
    get_district_bounds_and_center,
    get_district_feature,
    load_operators
)

# Operator Color Palette
OPERATOR_COLORS = {
    "Reliance Jio": "#0078FF",       # Telecom Blue
    "Bharti Airtel": "#E60000",      # Airtel Red
    "Vodafone Idea (Vi)": "#FF9900", # Vi Orange/Amber
    "BSNL": "#009933"                # BSNL Green
}


def build_karnataka_map(
    district_name: str,
    towers_df: pd.DataFrame,
    coverage_mode: str = "Coverage Zones (Non-Overlapping)",
    selected_operator: str = "All Operators",
    max_towers_to_render: int = 1200,
    simulated_users_df: Optional[pd.DataFrame] = None,
    heatmap_data: Optional[List[List[float]]] = None,
    heatmap_metric: str = "RSRP",
    ris_panels: Optional[List[Any]] = None,
    ris_config: Optional[Any] = None,
    problem_zones: Optional[List[Any]] = None,
    classified_grid_data: Optional[Dict[str, Any]] = None
) -> folium.Map:
    """
    Constructs an interactive Folium map centered on the selected district with:
    - Base maps (OpenStreetMap, Esri Satellite, CartoDB)
    - District boundary polygon
    - Physical mobile towers clustered by operator
    - Mutually exclusive non-overlapping RSRP coverage grid
    - Simulated User Equipment (UEs) with live digital twin telemetry
    - [Stage 3 Multi-RIS] Multiple RIS panels with directional reflection sectors
    - [Stage 3 Multi-RIS] Coverage gap zones categorized by severity
    - [Stage 3 Multi-RIS] Highlighted halos for UEs improved by the multi-RIS network
    """
    # Normalize RIS panels input (support single ris_config or list ris_panels)
    active_panels = []
    if ris_panels is not None:
        active_panels = ris_panels
    elif ris_config is not None:
        active_panels = [ris_config]

    # 1. Determine map center and bounding coordinates
    center, bounds = get_district_bounds_and_center(district_name)

    # 2. Initialize Base Map
    m = folium.Map(
        location=center,
        zoom_start=10 if district_name != "All Karnataka" else 8,
        tiles=None,
        control_scale=True,
        prefer_canvas=True
    )

    # 3. Add Basemap Tile Layers
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap (Standard)",
        overlay=False,
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri Satellite Imagery",
        overlay=False,
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles="CartoDB positron",
        name="CartoDB Positron (Clean View)",
        overlay=False,
        control=True
    ).add_to(m)

    # 4. Add District Administrative Boundary Polygon
    dist_feat = get_district_feature(district_name)
    if dist_feat:
        boundary_layer = folium.FeatureGroup(name=f"Boundary: {district_name}", show=True)
        folium.GeoJson(
            dist_feat,
            name=f"{district_name} Boundary",
            style_function=lambda x: {
                "fillColor": "#1565C0",
                "fillOpacity": 0.05,
                "color": "#0D47A1",
                "weight": 3,
                "dashArray": "5, 5"
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["NAME_2"] if "NAME_2" in dist_feat["properties"] else list(dist_feat["properties"].keys())[:2],
                aliases=["District:"],
                style="font-family: sans-serif; font-size: 13px; font-weight: bold;"
            )
        ).add_to(boundary_layer)
        boundary_layer.add_to(m)

    # 5. [Stage 3 Multi-RIS] Add Spatial Problem Gap Zones Overlay
    if problem_zones is not None and len(problem_zones) > 0:
        gap_layer = folium.FeatureGroup(name=f"⚠️ Coverage Gap Zones ({len(problem_zones)})", show=True)

        for zone in problem_zones:
            zone_color = zone.severity_color

            gap_popup_html = f"""
            <div style="font-family: 'Segoe UI', Tahoma, sans-serif; min-width: 260px; line-height: 1.4;">
                <div style="background-color: {zone_color}; color: white; padding: 7px 10px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 13px;">
                    ⚠️ {zone.zone_id}: {zone.severity_label}
                </div>
                <div style="padding: 10px; border: 1px solid #E2E8F0; border-top: none; border-radius: 0 0 6px 6px; background: white;">
                    <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Affected UEs:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">{zone.num_affected_ues} UEs</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Mean Baseline RSRP:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right; color: {zone_color};">{zone.mean_rsrp_dbm} dBm</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Mean Baseline SINR:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">{zone.mean_sinr_db} dB</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Nearest Donor Tower:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">Tower #{zone.nearest_tower_id} ({zone.nearest_tower_dist_km} km)</td>
                        </tr>
                        <tr>
                            <td style="padding: 3px 0; color: #64748B;">RIS Feasibility:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right; color: {'#059669' if zone.is_ris_feasible else '#DC2626'};">
                                {'✓ RIS Feasible' if zone.is_ris_feasible else '✗ Requires New Tower'}
                            </td>
                        </tr>
                    </table>
                    <div style="margin-top: 6px; font-size: 10px; color: #475569; font-style: italic;">
                        {zone.feasibility_reason}
                    </div>
                </div>
            </div>
            """

            folium.Circle(
                location=[zone.centroid_lat, zone.centroid_lon],
                radius=zone.radius_km * 1000.0,
                color=zone_color,
                weight=2,
                dash_array="5, 5" if zone.is_ris_feasible else "8, 3",
                fill=True,
                fill_color=zone_color,
                fill_opacity=0.15,
                popup=folium.Popup(gap_popup_html, max_width=300),
                tooltip=f"Coverage Gap: {zone.zone_id} ({zone.severity_label})"
            ).add_to(gap_layer)

        gap_layer.add_to(m)

    # 6. Add Spatial RF Heatmap Overlay (if active)
    if heatmap_data is not None and len(heatmap_data) > 0:
        heat_title = f"🔥 RF Heatmap: {heatmap_metric} (3GPP RMa)"
        heat_layer = folium.FeatureGroup(name=heat_title, show=False)
        plugins.HeatMap(
            heatmap_data,
            min_opacity=0.35,
            radius=24,
            blur=18,
            max_zoom=13
        ).add_to(heat_layer)
        heat_layer.add_to(m)

    # 7. Add Non-Overlapping Cellular Coverage Grid Layer
    if classified_grid_data is not None and "geojson" in classified_grid_data and coverage_mode != "None (Towers Only)":
        grid_geojson = classified_grid_data["geojson"]
        summary = classified_grid_data.get("summary", {})
        counts = summary.get("counts", {})

        layer_title = (
            f"📶 Non-Overlapping Coverage Grid "
            f"[🟢 {counts.get('Strong', 0)} | 🟡 {counts.get('Moderate', 0)} | 🟠 {counts.get('Weak', 0)} | 🔴 {counts.get('Uncovered', 0)}]"
        )
        cov_layer = folium.FeatureGroup(name=layer_title, show=True)

        folium.GeoJson(
            grid_geojson,
            name="Coverage Grid",
            style_function=lambda feature: {
                "fillColor": feature["properties"]["fill_color"],
                "color": feature["properties"]["color"],
                "weight": 0.8,
                "fillOpacity": 0.38,
                "opacity": 0.65
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["category_badge", "threshold_str", "rsrp_str", "serving_info"],
                aliases=["Coverage Tier:", "Standard:", "Predicted RSRP:", "Serving Tower:"],
                style="font-family: 'Segoe UI', Tahoma, sans-serif; font-size: 12px; font-weight: 500;"
            )
        ).add_to(cov_layer)
        cov_layer.add_to(m)

    # 8. Add Physical Mobile Network Towers Layer (grouped by operator with MarkerCluster)
    op_clusters = {}
    for op_name, op_color in OPERATOR_COLORS.items():
        if selected_operator in ["All Operators", op_name]:
            op_clusters[op_name] = plugins.MarkerCluster(
                name=f"🗼 {op_name} ({len(towers_df[towers_df['operator'] == op_name]):,} Towers)",
                overlay=True,
                control=True,
                options={"maxClusterRadius": 35, "disableClusteringAtZoom": 14}
            )

    if district_name != "All Karnataka" or len(towers_df) <= max_towers_to_render:
        render_df = towers_df
    else:
        render_df = towers_df.sample(max_towers_to_render, random_state=42)

    for _, row in render_df.iterrows():
        op_name = row["operator"]
        if op_name not in op_clusters:
            continue

        color = OPERATOR_COLORS.get(op_name, "#555555")

        popup_html = f"""
        <div style="font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; min-width: 260px; line-height: 1.4;">
            <div style="background-color: {color}; color: white; padding: 8px 12px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 14px;">
                🗼 {op_name} Tower
            </div>
            <div style="padding: 10px; border: 1px solid #E0E0E0; border-top: none; border-radius: 0 0 6px 6px; background-color: #FFFFFF;">
                <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Site ID (DoT):</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right;">#{row['site_id']}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">District:</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right;">{row['district']}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Structure:</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right;">{row['tower_structure']} Mount</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Technology:</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right; color: #1565C0;">{row['technology']}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Antenna Height:</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right;">{row['antenna_height_m']} m AGL</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Tx Power:</td>
                        <td style="padding: 4px 0; font-weight: bold; text-align: right;">{row['tx_power_dbm']} dBm (20W)</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #F0F0F0;">
                        <td style="padding: 4px 0; color: #666;">Coordinates:</td>
                        <td style="padding: 4px 0; font-family: monospace; font-size: 11px; text-align: right;">{row['lat']:.5f}, {row['lon']:.5f}</td>
                    </tr>
                </table>
                <div style="margin-top: 8px; padding: 4px 6px; background-color: #E8F5E9; border-left: 3px solid #2E7D32; font-size: 10px; color: #1B5E20;">
                    ✓ <b>VERIFIED INFRASTRUCTURE</b>: DoT Tarang Sanchar Registry
                </div>
            </div>
        </div>
        """

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=6 if row["tower_structure"] == "Ground" else 5,
            color="#FFFFFF",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.92,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"{op_name} (#{row['site_id']}) - {row['tower_structure']}"
        ).add_to(op_clusters[op_name])

    for cluster in op_clusters.values():
        cluster.add_to(m)

    # 9. [Stage 3 Multi-RIS] Add Multiple 6G RIS Metasurface Panels & Reflection Beams
    if len(active_panels) > 0:
        ris_layer = folium.FeatureGroup(name=f"🛡️ 6G Multi-RIS Deployment ({len(active_panels)} Panels)", show=True)

        for p_idx, ris_p in enumerate(active_panels):
            # Donor Base Station to RIS Feeder Link
            if ris_p.serving_tower_lat is not None and ris_p.serving_tower_lon is not None:
                folium.PolyLine(
                    locations=[
                        [ris_p.serving_tower_lat, ris_p.serving_tower_lon],
                        [ris_p.lat, ris_p.lon]
                    ],
                    color="#7C3AED",
                    weight=2.5,
                    dash_array="5, 5",
                    opacity=0.8,
                    tooltip=f"Donor Feeder: BS #{ris_p.serving_tower_id} -> {ris_p.ris_id} ({ris_p.serving_tower_dist_km} km)"
                ).add_to(ris_layer)

            # 1,000m (1 km) Target Geometric Coverage Radius Circle
            radius_m = float(getattr(ris_p, 'target_radius_m', 1000.0))
            is_rcco = str(ris_p.ris_id).startswith("RCCO")
            ring_color = "#D97706" if is_rcco else "#7C3AED"
            ring_fill = "#F59E0B" if is_rcco else "#8B5CF6"
            folium.Circle(
                location=[ris_p.lat, ris_p.lon],
                radius=radius_m,
                color=ring_color,
                weight=2.0,
                dash_array="5, 5",
                fill=True,
                fill_color=ring_fill,
                fill_opacity=0.13,
                tooltip=f"{'🦅' if is_rcco else '🛡️'} {ris_p.ris_id}: 1,000m {'RCCO-Optimized' if is_rcco else 'Geometric'} Radius (Donor: Tower #{ris_p.serving_tower_id})"
            ).add_to(ris_layer)

            # Construct directional reflection beam sector polygon (~1,000m / 0.009 deg)
            beam_radius_deg = 0.0090
            start_angle = math.radians(ris_p.azimuth_deg - ris_p.beamwidth_deg / 2.0)
            end_angle = math.radians(ris_p.azimuth_deg + ris_p.beamwidth_deg / 2.0)
            num_arc_pts = 12

            sector_poly = [[ris_p.lat, ris_p.lon]]
            for a in np.linspace(start_angle, end_angle, num_arc_pts):
                p_lat = ris_p.lat + beam_radius_deg * math.cos(a)
                p_lon = ris_p.lon + (beam_radius_deg / math.cos(math.radians(ris_p.lat))) * math.sin(a)
                sector_poly.append([p_lat, p_lon])
            sector_poly.append([ris_p.lat, ris_p.lon])

            folium.Polygon(
                locations=sector_poly,
                color="#F59E0B" if is_rcco else "#8B5CF6",
                weight=1.5,
                fill=True,
                fill_color="#FDE68A" if is_rcco else "#C4B5FD",
                fill_opacity=0.22,
                tooltip=f"{ris_p.ris_id} Beam Sector (Target: {ris_p.target_zone_id or 'Fringe'}, Heading: {ris_p.azimuth_deg}°)"
            ).add_to(ris_layer)

            header_bg = "#B45309" if is_rcco else "#6D28D9"
            card_border = "#FDE68A" if is_rcco else "#DDD6FE"
            badge_icon = "🦅" if is_rcco else "🛡️"
            badge_label = "RCCO-Optimized 3D RIS Panel" if is_rcco else "6G RIS Metasurface Panel"

            ris_popup_html = f"""
            <div style="font-family: 'Segoe UI', Tahoma, sans-serif; min-width: 270px; line-height: 1.4;">
                <div style="background-color: {header_bg}; color: white; padding: 7px 10px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 13px;">
                    {badge_icon} {ris_p.ris_id}: {badge_label}
                </div>
                <div style="padding: 10px; border: 1px solid {card_border}; border-top: none; border-radius: 0 0 6px 6px; background: white;">
                    <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Target Gap:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right; color: #7C3AED;">{ris_p.target_zone_id or 'General Fringe'}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Reflecting Elements (N):</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">{ris_p.n_elements} Elements</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Array Gain:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right; color: #059669;">+{20.0 * math.log10(ris_p.n_elements) + 2.0:.1f} dB</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Azimuth Boresight:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">{ris_p.azimuth_deg}° (Aperture: {ris_p.beamwidth_deg}°)</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Mounting Elevation:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">{ris_p.height_m} m AGL (3D Optimized)</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F5F3FF;">
                            <td style="padding: 3px 0; color: #5B21B6;">Donor Base Station:</td>
                            <td style="padding: 3px 0; font-weight: bold; text-align: right;">Tower #{ris_p.serving_tower_id} ({ris_p.serving_tower_dist_km} km)</td>
                        </tr>
                        <tr>
                            <td style="padding: 3px 0; color: #5B21B6;">Coordinates:</td>
                            <td style="padding: 3px 0; font-family: monospace; font-size: 11px; text-align: right;">{ris_p.lat:.5f}, {ris_p.lon:.5f}</td>
                        </tr>
                    </table>
                    <div style="margin-top: 6px; padding: 4px 6px; background-color: #FEF3C7 if is_rcco else #F5F3FF; border-left: 3px solid {'#D97706' if is_rcco else '#7C3AED'}; font-size: 10px; color: {'#92400E' if is_rcco else '#5B21B6'};">
                        ⚡ {'AI-Optimized: 3D coordinates, azimuth & power joint solution' if is_rcco else 'Cost: ~₹3.2 Lakhs (Saved ~₹35 Lakhs macro tower)'}
                    </div>
                </div>
            </div>
            """

            folium.CircleMarker(
                location=[ris_p.lat, ris_p.lon],
                radius=9 if is_rcco else 8,
                color="#FFFFFF",
                weight=2.0,
                fill=True,
                fill_color="#D97706" if is_rcco else "#6D28D9",
                fill_opacity=1.0,
                popup=folium.Popup(ris_popup_html, max_width=300),
                tooltip=f"{badge_icon} {ris_p.ris_id} (Target: {ris_p.target_zone_id or 'Fringe'})"
            ).add_to(ris_layer)

        ris_layer.add_to(m)

    # 10. Add Simulated User Equipment (UEs) Layer
    if simulated_users_df is not None and len(simulated_users_df) > 0:
        ue_layer = folium.FeatureGroup(name=f"📱 Simulated Users / UEs ({len(simulated_users_df):,})", show=True)

        for _, ue in simulated_users_df.iterrows():
            ue_color = ue.get("status_color", "#00C853")
            ue_badge = ue.get("status_badge", "🟢 Optimal")
            is_improved = ue.get("is_improved", False)
            delta_sinr = ue.get("delta_sinr_db", 0.0)
            delta_tp = ue.get("delta_throughput_mbps", 0.0)
            assisting_ris = ue.get("assisting_ris_id", "None")

            ris_delta_rows = ""
            if "sinr_baseline" in ue and assisting_ris != "None":
                delta_sign = "+" if delta_sinr >= 0 else ""
                tp_sign = "+" if delta_tp >= 0 else ""
                ris_delta_rows = f"""
                <tr style="border-bottom: 1px solid #F1F5F9; background-color: #ECFDF5;">
                    <td style="padding: 3px 0; color: #047857; font-weight: bold;">Assisting Metasurface:</td>
                    <td style="padding: 3px 0; font-weight: bold; text-align: right; color: #6D28D9;">{assisting_ris}</td>
                </tr>
                <tr style="border-bottom: 1px solid #F1F5F9; background-color: #ECFDF5;">
                    <td style="padding: 3px 0; color: #047857; font-weight: bold;">Multi-RIS Boost (ΔSINR):</td>
                    <td style="padding: 3px 0; font-weight: bold; text-align: right; color: #059669;">{delta_sign}{delta_sinr} dB</td>
                </tr>
                <tr style="border-bottom: 1px solid #F1F5F9; background-color: #ECFDF5;">
                    <td style="padding: 3px 0; color: #047857; font-weight: bold;">Throughput Boost (ΔR):</td>
                    <td style="padding: 3px 0; font-weight: bold; text-align: right; color: #059669;">{tp_sign}{delta_tp} Mbps</td>
                </tr>
                """

            ue_popup_html = f"""
            <div style="font-family: 'Segoe UI', Tahoma, sans-serif; min-width: 275px; line-height: 1.4;">
                <div style="background-color: #1E293B; color: white; padding: 7px 10px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 13px;">
                    📱 {ue['user_id']} ({ue_badge}) {'⭐ RIS IMPROVED' if is_improved else ''}
                </div>
                <div style="padding: 10px; border: 1px solid #E2E8F0; border-top: none; border-radius: 0 0 6px 6px; background-color: #FFFFFF;">
                    <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Device:</td>
                            <td style="padding: 3px 0; font-weight: 600; text-align: right;">{ue['device_type']}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Application:</td>
                            <td style="padding: 3px 0; font-weight: 600; text-align: right;">{ue['application']}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Donor Tower:</td>
                            <td style="padding: 3px 0; font-weight: 600; text-align: right;">#{ue['serving_tower_id']} ({ue['serving_operator']})</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Distance to Tower:</td>
                            <td style="padding: 3px 0; font-weight: 600; text-align: right;">{ue['distance_km']} km</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">RSRP (Signal):</td>
                            <td style="padding: 3px 0; font-weight: 700; text-align: right; color: {ue_color};">{ue.get('rsrp_with_ris', ue.get('rsrp_dbm'))} dBm</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">SINR (Quality):</td>
                            <td style="padding: 3px 0; font-weight: 700; text-align: right; color: {ue_color};">{ue.get('sinr_with_ris', ue.get('sinr_db'))} dB</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Throughput:</td>
                            <td style="padding: 3px 0; font-weight: 700; text-align: right; color: #0284C7;">{ue.get('throughput_with_ris', ue.get('throughput_mbps'))} Mbps</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 3px 0; color: #64748B;">Air Latency:</td>
                            <td style="padding: 3px 0; font-weight: 600; text-align: right;">{ue.get('latency_with_ris', ue.get('latency_ms'))} ms</td>
                        </tr>
                        {ris_delta_rows}
                    </table>
                </div>
            </div>
            """

            if is_improved:
                folium.CircleMarker(
                    location=[ue["lat"], ue["lon"]],
                    radius=10,
                    color="#00E676",
                    weight=2.5,
                    fill=True,
                    fill_color="#69F0AE",
                    fill_opacity=0.35,
                    tooltip=f"⭐ Enhanced by {assisting_ris}: +{delta_sinr} dB SINR"
                ).add_to(ue_layer)

            folium.CircleMarker(
                location=[ue["lat"], ue["lon"]],
                radius=5,
                color="#FFFFFF",
                weight=1.2,
                fill=True,
                fill_color=ue_color,
                fill_opacity=0.95,
                popup=folium.Popup(ue_popup_html, max_width=320),
                tooltip=f"{ue['user_id']} ({ue_badge}) - {ue.get('throughput_with_ris', ue.get('throughput_mbps'))} Mbps"
            ).add_to(ue_layer)

        ue_layer.add_to(m)

    # 11. Add Interactive UI Controls
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    plugins.Fullscreen(position="topleft").add_to(m)
    plugins.MeasureControl(position="bottomleft", primary_length_unit="kilometers").add_to(m)
    plugins.Geocoder(position="topleft", add_marker=False).add_to(m)

    # 12. Add Floating HTML Legend with Stage 3 Multi-RIS Badges & Non-Overlapping Signal Zones
    grid_summary = classified_grid_data.get("summary", {}) if classified_grid_data else {}
    pcts = grid_summary.get("percentages", {})
    counts = grid_summary.get("counts", {})
    strong_pct = pcts.get("Strong", 0.0)
    mod_pct = pcts.get("Moderate", 0.0)
    weak_pct = pcts.get("Weak", 0.0)
    uncov_pct = pcts.get("Uncovered", 0.0)
    unknown_cnt = grid_summary.get("unknown_cells", 0)
    unknown_pct = grid_summary.get("unknown_pct_of_total", 0.0)

    unknown_html = f'<div><span style="display: inline-block; width: 10px; height: 10px; background: #78909C; border: 1px solid #546E7A; margin-right: 5px; border-radius: 2px;"></span><b>Unknown / N/A:</b> {unknown_cnt} cells ({unknown_pct}%)</div>' if unknown_cnt > 0 else ''

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 25px;
        right: 25px;
        z-index: 1000;
        background-color: rgba(255, 255, 255, 0.96);
        border: 2px solid #37474F;
        border-radius: 8px;
        padding: 12px 16px;
        font-family: 'Segoe UI', Tahoma, sans-serif;
        font-size: 11px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
        max-width: 320px;
    ">
        <div style="font-weight: bold; font-size: 12px; margin-bottom: 6px; color: #263238; border-bottom: 1px solid #CFD8DC; padding-bottom: 4px;">
            📡 Rural Karnataka Network Digital Twin
        </div>
        
        <div style="font-weight: 600; margin-bottom: 3px; color: #1E293B;">📶 Non-Overlapping Coverage (RSRP):</div>
        <div style="font-size: 10.5px; line-height: 1.5; margin-bottom: 6px;">
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #00C853; border: 1px solid #009624; margin-right: 5px; border-radius: 2px;"></span><b>Strong:</b> RSRP ≥ −85 dBm ({strong_pct}%)</div>
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #FFD600; border: 1px solid #C7A600; margin-right: 5px; border-radius: 2px;"></span><b>Moderate:</b> −100 ≤ RSRP < −85 dBm ({mod_pct}%)</div>
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #FF6D00; border: 1px solid #D84315; margin-right: 5px; border-radius: 2px;"></span><b>Weak:</b> −115 ≤ RSRP < −100 dBm ({weak_pct}%)</div>
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #059669; border: 1px solid #047857; margin-right: 5px; border-radius: 2px;"></span><b>🟢 6G RIS Improved:</b> RSRP ≥ −115 dBm</div>
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #8B5CF6; border: 1px solid #6D28D9; margin-right: 5px; border-radius: 2px;"></span><b>🟣 Within RIS Radius:</b> Still Weak (< −115 dBm)</div>
            <div><span style="display: inline-block; width: 10px; height: 10px; background: #D50000; border: 1px solid #B71C1C; margin-right: 5px; border-radius: 2px;"></span><b>🔴 Unresolved Gap:</b> RSRP < −115 dBm ({uncov_pct}%)</div>
            {unknown_html}
        </div>

        <div style="font-weight: 600; margin-bottom: 3px; color: #455A64; border-top: 1px solid #ECEFF1; padding-top: 4px;">Physical Base Stations:</div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 3px; margin-bottom: 6px;">
            <div><span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #0078FF; margin-right: 4px;"></span>Jio (405-861)</div>
            <div><span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #E60000; margin-right: 4px;"></span>Airtel (404-45)</div>
            <div><span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #FF9900; margin-right: 4px;"></span>Vi (404-44)</div>
            <div><span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #009933; margin-right: 4px;"></span>BSNL (404-71)</div>
        </div>

        <div style="font-weight: 600; margin-bottom: 3px; color: #6D28D9; border-top: 1px solid #ECEFF1; padding-top: 4px;">🛡️ Multi-RIS Deployment:</div>
        <div style="margin-bottom: 4px;">
            <span style="display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #6D28D9; margin-right: 4px;"></span> <b>RIS Metasurface Panel</b><br>
            <span style="display: inline-block; width: 12px; height: 7px; background: #C4B5FD; border: 1px solid #8B5CF6; margin-right: 4px;"></span> <b>Reflection Beam Sector</b><br>
            <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; border: 2px solid #00E676; margin-right: 4px;"></span> <b>⭐ RIS Improved User Halo</b>
        </div>

        <div style="font-weight: 600; margin-bottom: 3px; color: #DC2626; border-top: 1px solid #ECEFF1; padding-top: 4px;">⚠️ Coverage Problem Zones:</div>
        <div style="margin-bottom: 4px;">
            <span style="display: inline-block; width: 8px; height: 8px; border: 2px dashed #DC2626; border-radius: 50%; margin-right: 4px;"></span> <b>Dead Zone Gap</b><br>
            <span style="display: inline-block; width: 8px; height: 8px; border: 2px dashed #EA580C; border-radius: 50%; margin-right: 4px;"></span> <b>Cell-Edge Fringe Gap</b>
        </div>

        <div style="border-top: 1px solid #ECEFF1; padding-top: 5px; font-size: 10px; color: #546E7A; line-height: 1.2;">
            <b>CapEx Benchmark:</b> 1 Macro Tower ≈ ₹38L | 1 RIS Panel ≈ ₹3.2L
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if district_name != "All Karnataka":
        m.fit_bounds(bounds)

    return m
