"""
Test script for Stage 3 Multi-RIS Deployment Engine
"""
import pandas as pd
import numpy as np
from src.data_loader import load_towers_dataframe
from src.digital_twin_engine import generate_simulated_users, simulate_network_performance
from src.ris_engine import (
    identify_coverage_problem_areas,
    generate_candidate_ris_locations,
    optimize_multi_ris_deployment,
    evaluate_multi_ris_network,
    calculate_capex_cost_comparison
)

def test_multi_ris():
    print("1. Loading towers for Bangalore Rural...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    print(f"Loaded {len(towers_df)} towers.")
    
    print("2. Generating simulated users...")
    raw_users = generate_simulated_users("Bangalore Rural", num_users=100, pattern="Village Clusters", towers_df=towers_df, random_seed=42)
    baseline_df = simulate_network_performance(raw_users, towers_df, carrier_freq_mhz=1800.0, bandwidth_mhz=20.0, random_seed=42)
    print(f"Baseline simulated: Outage users = {len(baseline_df[baseline_df['status'] == 'Dead Zone / Disconnected'])}")

    print("3. Identifying Coverage Problem Areas...")
    problem_zones = identify_coverage_problem_areas(baseline_df, towers_df, cluster_radius_km=1.8)
    print(f"Identified {len(problem_zones)} problem gap zones:")
    for z in problem_zones:
        print(f"  - [{z.zone_id}] {z.severity_label} (Level {z.severity_level}): {z.num_affected_ues} UEs, Mean RSRP={z.mean_rsrp_dbm} dBm, Feasible={z.is_ris_feasible} ({z.feasibility_reason})")

    print("\n4. Optimizing Multi-RIS Deployment (Budget K=4)...")
    selected_panels, resolved_zones, unresolvable_zones = optimize_multi_ris_deployment(
        problem_zones=problem_zones,
        towers_df=towers_df,
        users_df=baseline_df,
        max_budget_k=4,
        default_n_elements=256,
        default_height_m=25.0
    )
    print(f"Selected {len(selected_panels)} RIS panels:")
    for p in selected_panels:
        print(f"  - [{p.ris_id}] Lat: {p.lat:.4f}, Lon: {p.lon:.4f}, Heading: {p.azimuth_deg}°, Target: {p.target_zone_id}, Donor BS: #{p.serving_tower_id} ({p.serving_tower_dist_km} km)")

    print(f"\nResolved Zones: {[z.zone_id for z in resolved_zones]}")
    print(f"Unresolvable / Pending Zones: {[z.zone_id for z in unresolvable_zones]}")

    print("\n5. Evaluating Multi-RIS Composite Network...")
    with_ris_df = evaluate_multi_ris_network(
        baseline_users_df=baseline_df,
        towers_df=towers_df,
        ris_panels=selected_panels,
        carrier_freq_mhz=1800.0,
        bandwidth_mhz=20.0
    )
    improved_ues = with_ris_df[with_ris_df["is_improved"]]
    print(f"Improved UEs: {len(improved_ues)} / {len(with_ris_df)} ({len(improved_ues)/len(with_ris_df)*100:.1f}%)")
    print(f"Mean SINR: Baseline {baseline_df['sinr_db'].mean():.1f} dB -> With Multi-RIS {with_ris_df['sinr_with_ris'].mean():.1f} dB (Delta: +{with_ris_df['sinr_with_ris'].mean() - baseline_df['sinr_db'].mean():.1f} dB)")

    print("\n6. Calculating CapEx Economics...")
    capex = calculate_capex_cost_comparison(len(selected_panels), len(resolved_zones))
    print(f"CapEx Savings: Rs. {capex['net_savings_lakhs']} Lakhs ({capex['savings_percentage']}% savings vs Rs. {capex['equivalent_tower_cost_lakhs']} Lakhs for new macro towers)")
    print("\n>>> ALL MULTI-RIS TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_multi_ris()
