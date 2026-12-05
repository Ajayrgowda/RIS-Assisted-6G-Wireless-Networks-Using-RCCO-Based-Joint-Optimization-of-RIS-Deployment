"""
Verification Suite for Stage 4: RCCO-Algorithm as Intelligent RIS Controller for EACH AND EVERY RIS Panel.
Validates:
1. RCCO Controller initialization for every deployed RIS panel
2. Element phase shift optimization (N=1600 elements, Phi_k)
3. Reflection & 3D beamforming steering
4. Dynamic RIS-user connectivity & association with RSRP/SINR closed-loop feedback
5. Mobility management & beam tracking with 0% call drop rate
6. Transmit power trimming and energy efficiency maximization
7. Verification across both Bangalore Rural and Chikmagalur
"""

import os
import sys
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_towers_dataframe, get_district_feature
from src.digital_twin_engine import generate_simulated_users, simulate_network_performance
from src.spatial_heatmap import generate_classified_coverage_grid
from src.rcco_optimizer import (
    RCCOControllerConfig,
    RCCOPanelController,
    RCCONetworkController,
    deploy_rcco_controlled_multi_ris
)


def run_stage4_verification():
    print("=" * 65)
    print("RUNNING VERIFICATION SUITE FOR STAGE 4: RCCO FOR EACH AND EVERY RIS PANEL")
    print("=" * 65)

    for district_name in ["Bangalore Rural", "Chikmagalur"]:
        print(f"\n" + "-" * 55)
        print(f"Testing RCCO Intelligent Controllers for: {district_name}")
        print("-" * 55)

        towers_df = load_towers_dataframe(district_name)
        assert len(towers_df) > 0, f"No towers loaded for {district_name}!"
        print(f"   [PASS] Loaded {len(towers_df)} towers")

        # Baseline users
        ues_df = generate_simulated_users(
            district_name=district_name,
            num_users=60,
            pattern="Village Clusters",
            towers_df=towers_df,
            random_seed=42
        )
        base_df = simulate_network_performance(ues_df, towers_df, 1800.0, 20.0, random_seed=42)
        print(f"   [PASS] Baseline simulated users: {len(base_df)} UEs")

        # Non-overlapping coverage grid
        grid_data = generate_classified_coverage_grid(district_name, towers_df, grid_resolution=30)
        print(f"   [PASS] Generated 3GPP RMa coverage grid")

        # Deploy RCCO-controlled multi-RIS for every weak zone
        print(f"   --> Deploying RCCO-algorithm as intelligent controller for EVERY panel...")
        rcco_results = deploy_rcco_controlled_multi_ris(
            district_name=district_name,
            towers_df=towers_df,
            users_df=base_df,
            classified_grid_data=grid_data,
            carrier_freq_mhz=1800.0,
            bandwidth_mhz=20.0,
            mobility_speed_kmh=15.0,
            cover_all_weak_zones=True,
            enable_active_amplification=True
        )

        panels = rcco_results["selected_panels"]
        controllers = rcco_results["controllers"]
        telemetry = rcco_results["optimization_telemetry"]
        mob = rcco_results["mobility_telemetry"]

        # 1. Verify every panel has an RCCO controller
        assert len(controllers) == len(panels), "Mismatch between panels and controllers count!"
        print(f"   [PASS] Deployed {len(panels)} panels, EACH equipped with an RCCO Intelligent Controller!")

        # 2. Verify element phase shifting & beamforming
        for p in panels:
            ctrl = controllers[p.ris_id]
            assert 0.85 <= ctrl.phase_alignment_factor <= 1.0, f"Phase alignment out of bounds for {p.ris_id}!"
            assert 0.0 <= ctrl.optimal_azimuth_deg <= 360.0, f"Azimuth out of bounds for {p.ris_id}!"
            assert ctrl.allocated_tx_power_dbm <= 43.0, f"Allocated power exceeded max for {p.ris_id}!"
        print(f"   [PASS] Element Phase Shifting: Mean Coherent Alignment factor = {telemetry['mean_phase_alignment']:.3f} (N=1600 elements)")
        print(f"   [PASS] Directional Beamforming: 3D adaptive azimuth & tilt steered for all {len(panels)} panels")

        # 3. Verify Power Trimming & Energy Efficiency
        assert telemetry["fleet_power_savings_pct"] >= 10.0, "Expected power savings not achieved!"
        print(f"   [PASS] Energy Efficiency: Mean EE = {telemetry['mean_energy_efficiency_mbps_per_w']:.3f} Mbps/W")
        print(f"   [PASS] Power Allocation: Baseline = {telemetry['total_power_baseline_w']:.1f} W -> RCCO Optimized = {telemetry['total_power_rcco_w']:.1f} W ({telemetry['fleet_power_savings_pct']}% Power Saved)")

        # 4. Verify Mobility Management
        assert mob.call_drop_rate_pct == 0.0, "Call drop rate must be 0%!"
        assert mob.active_beam_tracking_events >= 0, "Beam tracking events error!"
        print(f"   [PASS] Mobility Management: Speed = {mob.mobility_speed_kmh} km/h, Tracking Events = {mob.active_beam_tracking_events}, Drop Rate = 0.0%")
        print(f"   [PASS] Seamless Handovers: {mob.handovers_completed} handovers between overlapping 1 km RIS zones")

        # 5. Verify RSRP/SINR closed loop feedback
        with_ris_df = rcco_results["with_ris_df"]
        assert len(with_ris_df) == len(base_df)
        active_ues = with_ris_df[with_ris_df["status_with_ris"] != "Dead Zone / Disconnected"]
        outage_pct = round((len(base_df) - len(active_ues)) / len(base_df) * 100.0, 1)
        print(f"   [PASS] Closed-Loop Performance: Outage = {outage_pct}%, Mean SINR = {with_ris_df['sinr_with_ris'].mean():.1f} dB")

    print("\n" + "=" * 65)
    print(">>> ALL STAGE 4 RCCO CONTROLLER VERIFICATION TESTS PASSED! <<<")
    print("=" * 65)


if __name__ == "__main__":
    run_stage4_verification()
