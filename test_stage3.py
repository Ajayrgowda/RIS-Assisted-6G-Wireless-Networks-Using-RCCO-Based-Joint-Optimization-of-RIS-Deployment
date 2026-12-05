"""
Automated Verification Suite for Stage 3: 6G RIS Integration.
Tests:
1. Cascaded Path Loss and N^2 Array Gain Scaling (6 dB per doubling of N)
2. Directional Angular Aperture and Boresight Roll-off
3. Scenario A (Without RIS) vs. Scenario B (With RIS) Evaluation
4. Improved User Identification and Selective Enhancements
5. Folium Map Rendering with RIS Metasurface Layers
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import math
import pandas as pd
import numpy as np

from src.data_loader import load_towers_dataframe
from src.digital_twin_engine import generate_simulated_users, simulate_network_performance
from src.ris_engine import (
    RISConfig,
    compute_cascaded_path_loss,
    compute_angular_attenuation,
    evaluate_ris_enhancement,
    suggest_optimal_ris_location
)
from src.map_builder import build_karnataka_map


def test_cascaded_path_loss_and_scaling():
    print("1. Testing 6G Cascaded Path Loss & N^2 Array Gain Scaling...")
    # Distance: BS-to-RIS = 0.5 km, RIS-to-UE = 0.2 km, Freq = 1800 MHz
    pl_128 = compute_cascaded_path_loss(0.5, 0.2, 1800.0, n_elements=128, efficiency=0.90)
    pl_256 = compute_cascaded_path_loss(0.5, 0.2, 1800.0, n_elements=256, efficiency=0.90)
    pl_512 = compute_cascaded_path_loss(0.5, 0.2, 1800.0, n_elements=512, efficiency=0.90)

    delta_256_128 = pl_128 - pl_256  # Expected ~6.02 dB
    delta_512_128 = pl_128 - pl_512  # Expected ~12.04 dB

    print(f"   ✓ Cascaded PL (N=128): {pl_128:.2f} dB")
    print(f"   ✓ Cascaded PL (N=256): {pl_256:.2f} dB (Gain: +{delta_256_128:.2f} dB)")
    print(f"   ✓ Cascaded PL (N=512): {pl_512:.2f} dB (Gain: +{delta_512_128:.2f} dB)")

    assert abs(delta_256_128 - 6.02) < 0.1, f"Expected ~6.02 dB scaling, got {delta_256_128}"
    assert abs(delta_512_128 - 12.04) < 0.1, f"Expected ~12.04 dB scaling, got {delta_512_128}"


def test_angular_aperture():
    print("\n2. Testing Directional Angular Aperture & Boresight Windowing...")
    # RIS at lat=13.0, lon=77.5 facing South (180 deg)
    # UE1 directly south (bearing 180 deg) -> offset 0 deg
    att_boresight = compute_angular_attenuation(13.0, 77.5, 180.0, 12.99, 77.5)
    # UE2 southeast (bearing 135 deg) -> offset 45 deg
    att_45deg = compute_angular_attenuation(13.0, 77.5, 180.0, 12.99, 77.51)
    # UE3 north (behind panel, bearing 0 deg) -> offset 180 deg
    att_behind = compute_angular_attenuation(13.0, 77.5, 180.0, 13.01, 77.5)

    print(f"   ✓ Boresight Transmission (0° offset): {att_boresight:.3f}")
    print(f"   ✓ Side-Lobe Transmission (45° offset): {att_45deg:.3f}")
    print(f"   ✓ Back-Lobe Transmission (Behind panel): {att_behind:.3f}")

    assert att_boresight > 0.95, "Boresight transmission should be near 1.0"
    assert 0.1 < att_45deg < 0.8, "Side-lobe should experience angular roll-off"
    assert att_behind == 0.0, "Back-lobe must have zero reflection"


def test_scenario_a_vs_scenario_b():
    print("\n3. Testing Scenario A (Without RIS) vs. Scenario B (With RIS)...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    users_df = generate_simulated_users("Bangalore Rural", num_users=60, pattern="Village Clusters", towers_df=towers_df)
    
    # Baseline Scenario A
    base_df = simulate_network_performance(users_df, towers_df, carrier_freq_mhz=1800.0, bandwidth_mhz=20.0)
    
    # Auto-place RIS targeting weak fringe cluster
    ris_cfg = suggest_optimal_ris_location(base_df, towers_df, "Bangalore Rural")
    print(f"   ✓ Intelligent RIS Location: ({ris_cfg.lat}, {ris_cfg.lon}), Donor BS #{ris_cfg.serving_tower_id} ({ris_cfg.serving_tower_dist_km} km)")

    # Assisted Scenario B
    with_ris_df = evaluate_ris_enhancement(base_df, towers_df, ris_cfg, carrier_freq_mhz=1800.0, bandwidth_mhz=20.0)

    # Check metrics
    base_outage = (base_df["status"] == "Dead Zone / Disconnected").sum()
    ris_outage = (with_ris_df["status_with_ris"] == "Dead Zone / Disconnected").sum()
    improved_count = with_ris_df["is_improved"].sum()

    print(f"   ✓ Scenario A Outage: {base_outage}/60 UEs ({(base_outage/60)*100:.1f}%)")
    print(f"   ✓ Scenario B Outage: {ris_outage}/60 UEs ({(ris_outage/60)*100:.1f}%)")
    print(f"   ✓ Specifically Improved UEs: {improved_count}/60 ({(improved_count/60)*100:.1f}%)")
    print(f"   ✓ Mean SINR Delta: +{with_ris_df['delta_sinr_db'].mean():.2f} dB")
    print(f"   ✓ Peak User Throughput Boost: +{with_ris_df['delta_throughput_mbps'].max():.1f} Mbps")

    assert ris_outage <= base_outage, "RIS should reduce or maintain outage"
    assert improved_count > 0, "RIS should improve at least some users in its reflection zone"
    
    # Verify distant users (> 2km from RIS) receive zero change (physics compliance)
    distant_users = with_ris_df[with_ris_df["dist_to_ris_km"] > 2.0]
    if len(distant_users) > 0:
        max_dist_gain = distant_users["delta_sinr_db"].max()
        print(f"   ✓ Distant UEs (>2km from RIS) Max Gain: {max_dist_gain:.2f} dB (Strict localized reflection)")
        assert max_dist_gain == 0.0, "Distant users must receive zero cascaded gain"


def test_map_builder_stage3():
    print("\n4. Testing Folium Map Builder with 6G RIS Layers...")
    towers_df = load_towers_dataframe("Bangalore Rural")
    users_df = generate_simulated_users("Bangalore Rural", num_users=30, pattern="Village Clusters", towers_df=towers_df)
    base_df = simulate_network_performance(users_df, towers_df)
    ris_cfg = suggest_optimal_ris_location(base_df, towers_df, "Bangalore Rural")
    with_ris_df = evaluate_ris_enhancement(base_df, towers_df, ris_cfg)

    folium_map = build_karnataka_map(
        district_name="Bangalore Rural",
        towers_df=towers_df,
        coverage_mode="Coverage Rings",
        selected_operator="All Operators",
        max_towers_to_render=200,
        simulated_users_df=with_ris_df,
        ris_config=ris_cfg
    )

    html_output = folium_map.get_root().render()
    print(f"   ✓ Stage 3 Map generated successfully! HTML size: {len(html_output):,} bytes")
    assert len(html_output) > 5000
    assert "RIS Metasurface" in html_output
    assert "Reflection Beam" in html_output


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING VERIFICATION SUITE FOR STAGE 3: RIS INTEGRATION")
    print("=" * 60)
    try:
        test_cascaded_path_loss_and_scaling()
        test_angular_aperture()
        test_scenario_a_vs_scenario_b()
        test_map_builder_stage3()
        print("\n" + "=" * 60)
        print(">>> ALL STAGE 3 VERIFICATION TESTS PASSED SUCCESSFULLY! <<<")
        print("=" * 60)
    except AssertionError as e:
        print(f"\n❌ Assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
