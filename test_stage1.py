"""
Automated Verification Suite for Stage 1: Real Geographical Map of Rural Karnataka.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
from src.data_loader import (
    load_districts_geojson,
    get_available_districts,
    load_towers_dataframe,
    get_district_statistics,
    load_metadata
)
from src.propagation_models import (
    okumura_hata_path_loss,
    three_gpp_rma_path_loss,
    calculate_rsrp,
    classify_signal,
    compute_coverage_radius_km
)
from src.map_builder import build_karnataka_map


def test_data_loader():
    print("1. Testing Data Loader...")
    districts = get_available_districts()
    print(f"   ✓ Loaded {len(districts)} Karnataka districts")
    assert len(districts) >= 20, f"Expected >= 20 districts, got {len(districts)}"
    print(f"   ✓ Sample districts: {', '.join(districts[:5])}")

    # Test loading towers for Bangalore Rural
    b_rural_df = load_towers_dataframe("Bangalore Rural")
    print(f"   ✓ Bangalore Rural towers count: {len(b_rural_df)}")
    assert len(b_rural_df) > 500, f"Expected > 500 towers in Bangalore Rural, got {len(b_rural_df)}"

    # Test operator distribution
    ops = b_rural_df["operator"].value_counts().to_dict()
    print(f"   ✓ Operator breakdown: {ops}")
    for expected_op in ["Reliance Jio", "Bharti Airtel", "Vodafone Idea (Vi)", "BSNL"]:
        assert expected_op in ops, f"Missing operator {expected_op}"

    # Test metadata
    meta = load_metadata()
    print(f"   ✓ Metadata loaded with {len(meta.get('datasets', []))} recorded datasets")
    assert len(meta.get("datasets", [])) >= 2


def test_propagation_models():
    print("\n2. Testing Wireless Propagation Engine...")
    # 2 km distance test
    pl_hata = okumura_hata_path_loss(2.0, 1800, hb=35.0, area_type="rural")
    pl_rma = three_gpp_rma_path_loss(2.0, 1.8, hbs=35.0, is_los=True)
    rsrp = calculate_rsrp(43.0, 15.0, 0.0, pl_hata)
    cls = classify_signal(rsrp)
    r_strong = compute_coverage_radius_km(43.0, 1800, 35.0, -85.0, "rural")
    r_mod = compute_coverage_radius_km(43.0, 1800, 35.0, -100.0, "rural")

    print(f"   ✓ Okumura-Hata 2km Rural PL: {pl_hata:.2f} dB")
    print(f"   ✓ 3GPP RMa 2km LOS PL: {pl_rma:.2f} dB")
    print(f"   ✓ Computed RSRP at 2km: {rsrp:.2f} dBm ({cls['label']})")
    print(f"   ✓ Calculated Strong Signal Coverage Radius (RSRP >= -85 dBm): {r_strong} km")
    print(f"   ✓ Calculated Moderate Coverage Radius (RSRP >= -100 dBm): {r_mod} km")

    assert 80.0 <= pl_hata <= 140.0, f"Unreasonable Hata PL: {pl_hata}"
    assert 1.0 <= r_strong <= 4.0, f"Unreasonable strong radius: {r_strong}"


def test_map_builder():
    print("\n3. Testing Folium Map Builder...")
    b_rural_df = load_towers_dataframe("Bangalore Rural")
    folium_map = build_karnataka_map(
        district_name="Bangalore Rural",
        towers_df=b_rural_df,
        coverage_mode="Coverage Rings",
        selected_operator="All Operators",
        max_towers_to_render=300
    )
    html_output = folium_map.get_root().render()
    print(f"   ✓ Map generated successfully! Output HTML size: {len(html_output):,} bytes")
    assert len(html_output) > 5000, "Map HTML unexpectedly empty!"
    assert "OpenStreetMap" in html_output
    assert "Tarang Sanchar" in html_output


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING VERIFICATION SUITE FOR STAGE 1")
    print("=" * 60)
    try:
        test_data_loader()
        test_propagation_models()
        test_map_builder()
        print("\n" + "=" * 60)
        print(">>> ALL STAGE 1 VERIFICATION TESTS PASSED SUCCESSFULLY! <<<")
        print("=" * 60)
    except AssertionError as e:
        print(f"\n❌ Assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
