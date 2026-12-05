"""
Automated Verification Suite for Stage 2: Wireless Network Digital Twin.
Tests:
1. Demographic UE Generation within district polygon
2. Multi-Cell Channel Simulation (Path Loss, Shadowing, Inter-Cell Interference)
3. 3GPP KPIs (RSRP, SINR, Shannon Throughput, Latency, Outage Classification)
4. 2D Spatial RF Heatmap Grid generation
5. Folium Map rendering with UEs and Heatmaps
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np

from src.data_loader import load_towers_dataframe, get_available_districts
from src.digital_twin_engine import (
    generate_simulated_users,
    simulate_network_performance,
    compute_digital_twin_kpis
)
from src.spatial_heatmap import generate_rf_heatmap_data
from src.map_builder import build_karnataka_map


def test_user_generation():
    print("1. Testing Demographic User Equipment (UE) Generator...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    
    # Test Village Clusters
    users_vc = generate_simulated_users("Bangalore Rural", num_users=50, pattern="Village Clusters", towers_df=towers_df)
    print(f"   ✓ Generated {len(users_vc)} UEs under Village Clusters pattern")
    assert len(users_vc) == 50
    assert "user_id" in users_vc.columns
    assert "environment" in users_vc.columns
    assert (users_vc["environment"] == "Village Settlement").all()

    # Test Farmland Dispersed
    users_fl = generate_simulated_users("Bangalore Rural", num_users=40, pattern="Farmland Dispersed", towers_df=towers_df)
    print(f"   ✓ Generated {len(users_fl)} UEs under Farmland Dispersed pattern")
    assert len(users_fl) == 40
    assert (users_fl["environment"] == "Agricultural Farmland").all()


def test_channel_physics_and_interference():
    print("\n2. Testing Multi-Cell Channel Physics & Interference Simulation...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    users_df = generate_simulated_users("Bangalore Rural", num_users=60, pattern="Village Clusters", towers_df=towers_df)
    
    sim_results = simulate_network_performance(
        users_df=users_df,
        towers_df=towers_df,
        carrier_freq_mhz=1800.0,
        bandwidth_mhz=20.0,
        enable_shadowing=True,
        enable_interference=True
    )
    
    print(f"   ✓ Simulated {len(sim_results)} UEs successfully")
    assert "rsrp_dbm" in sim_results.columns
    assert "sinr_db" in sim_results.columns
    assert "throughput_mbps" in sim_results.columns
    assert "latency_ms" in sim_results.columns

    # Verify RSRP is in realistic cellular range (-130 dBm to -60 dBm)
    mean_rsrp = sim_results["rsrp_dbm"].mean()
    print(f"   ✓ Mean RSRP across UEs: {mean_rsrp:.1f} dBm")
    assert -125.0 <= mean_rsrp <= -65.0, f"Unreasonable mean RSRP: {mean_rsrp}"

    # Verify SINR is in realistic range (-15 dB to +30 dB)
    mean_sinr = sim_results["sinr_db"].mean()
    print(f"   ✓ Mean SINR across UEs: {mean_sinr:.1f} dB")
    assert -15.0 <= mean_sinr <= 30.0, f"Unreasonable mean SINR: {mean_sinr}"

    # Verify Throughput (0 to 100 Mbps)
    max_tp = sim_results["throughput_mbps"].max()
    print(f"   ✓ Peak Throughput observed: {max_tp:.1f} Mbps")
    assert 0.0 <= max_tp <= 120.0, f"Unreasonable peak throughput: {max_tp}"

    # Verify KPIs aggregator
    kpis = compute_digital_twin_kpis(sim_results)
    print(f"   ✓ Computed Digital Twin KPIs: Connected={kpis['connected_users']}, Outage={kpis['outage_rate_pct']}%, AvgLatency={kpis['average_latency_ms']}ms")
    assert kpis["total_simulated_users"] == 60


def test_spatial_rf_heatmap():
    print("\n3. Testing Spatial RF Heatmap Generator...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    # Low-res test grid
    heatmap_pts = generate_rf_heatmap_data("Bangalore Rural", towers_df, grid_resolution=12, metric="RSRP")
    print(f"   ✓ Generated {len(heatmap_pts)} 2D geographic RF grid evaluation points")
    assert len(heatmap_pts) > 20
    assert len(heatmap_pts[0]) == 3  # [lat, lon, weight]
    assert 0.0 <= heatmap_pts[0][2] <= 1.0


def test_map_builder_stage2():
    print("\n4. Testing Folium Map Builder with Digital Twin Layers...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    users_df = generate_simulated_users("Bangalore Rural", num_users=30, pattern="Village Clusters", towers_df=towers_df)
    sim_results = simulate_network_performance(users_df, towers_df)
    heatmap_pts = generate_rf_heatmap_data("Bangalore Rural", towers_df, grid_resolution=10, metric="RSRP")

    folium_map = build_karnataka_map(
        district_name="Bangalore Rural",
        towers_df=towers_df,
        coverage_mode="Coverage Rings",
        selected_operator="All Operators",
        max_towers_to_render=200,
        simulated_users_df=sim_results,
        heatmap_data=heatmap_pts,
        heatmap_metric="RSRP"
    )
    
    html_output = folium_map.get_root().render()
    print(f"   ✓ Digital Twin Map generated successfully! HTML size: {len(html_output):,} bytes")
    assert len(html_output) > 5000
    assert "Simulated Users" in html_output
    assert "RF Heatmap" in html_output


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING VERIFICATION SUITE FOR STAGE 2: DIGITAL TWIN")
    print("=" * 60)
    try:
        test_user_generation()
        test_channel_physics_and_interference()
        test_spatial_rf_heatmap()
        test_map_builder_stage2()
        print("\n" + "=" * 60)
        print(">>> ALL STAGE 2 VERIFICATION TESTS PASSED SUCCESSFULLY! <<<")
        print("=" * 60)
    except AssertionError as e:
        print(f"\n❌ Assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
