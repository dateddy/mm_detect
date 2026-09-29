#!/usr/bin/env python3
"""
Verification tests for metadata feature scaling.

Tests fit_metadata_scaler / apply_metadata_scaler (RobustScaler) to ensure:
1. Scaler is fit on train only and not modified by transform calls
2. Scaled train features are centered (median ~ 0)
3. No NaN or Inf in output for finite input
4. Scaling is deterministic
5. Saved scaler (metadata_scaler.pkl) reproduces identical output
6. Missing and non-numeric columns are skipped, other columns untouched
7. Input DataFrame is not mutated, output shape is preserved
"""

import sys
import pickle
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.fb_ads_vn.adapter.preprocessing import fit_metadata_scaler, apply_metadata_scaler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


METADATA_COLS = [
    "FB_only_flag", "all_targeted",
    "repeated_text_ratio", "exclamation_ratio", "caps_word_ratio",
    "ads_per_page", "text_length", "burstiness",
    "launch_delay", "ads_duration", "avg_ad_duration",
    "num_countries", "platform_count", "emoji_count",
    "repeated_punct_count", "url_count",
]


def create_synthetic_metadata(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create synthetic metadata DataFrame for testing."""
    np.random.seed(seed)

    df = pd.DataFrame({
        # Binary features (0 or 1)
        "FB_only_flag": np.random.binomial(1, 0.3, n_samples),
        "all_targeted": np.random.binomial(1, 0.5, n_samples),

        # Ratio features (0 to 1)
        "repeated_text_ratio": np.random.uniform(0, 1, n_samples),
        "exclamation_ratio": np.random.uniform(0, 0.5, n_samples),
        "caps_word_ratio": np.random.uniform(0, 1, n_samples),

        # Heavy-tailed counts
        "ads_per_page": np.random.exponential(10, n_samples),
        "text_length": np.random.exponential(500, n_samples),
        "burstiness": np.random.exponential(5, n_samples),
        "launch_delay": np.random.exponential(50, n_samples),
        "ads_duration": np.random.exponential(100, n_samples),
        "avg_ad_duration": np.random.exponential(30, n_samples),

        # Discrete counts
        "num_countries": np.random.poisson(10, n_samples) + 1,
        "platform_count": np.random.randint(1, 6, n_samples),
        "emoji_count": np.random.poisson(2, n_samples),
        "repeated_punct_count": np.random.poisson(3, n_samples),
        "url_count": np.random.poisson(2, n_samples),

        # Non-metadata columns that must pass through untouched
        "emojis_in_text": ["😀"] * n_samples,
        "misinformation": np.random.binomial(1, 0.4, n_samples),
    })

    return df


def _fit(train_df: pd.DataFrame, tmpdir: str):
    return fit_metadata_scaler(train_df, METADATA_COLS, tmpdir)


def test_train_only_fitting():
    """Test 1: Scaler statistics come from train and are not changed by transforms."""
    logger.info("=" * 70)
    logger.info("TEST 1: Train-Only Fitting (No Data Leakage)")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500, seed=42)
    val_df = create_synthetic_metadata(n_samples=100, seed=123)
    test_df = create_synthetic_metadata(n_samples=100, seed=456)

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)

    expected_center = train_df[METADATA_COLS].median().values
    np.testing.assert_allclose(scaler.center_, expected_center)
    logger.info("  center_ equals train medians")

    center_before, scale_before = scaler.center_.copy(), scaler.scale_.copy()
    apply_metadata_scaler(val_df, METADATA_COLS, scaler)
    apply_metadata_scaler(test_df, METADATA_COLS, scaler)

    np.testing.assert_array_equal(scaler.center_, center_before)
    np.testing.assert_array_equal(scaler.scale_, scale_before)

    logger.info("✓ PASSED: Scaler not modified by transform calls\n")
    return True


def test_train_features_centered():
    """Test 2: Scaled train features have median ~ 0."""
    logger.info("=" * 70)
    logger.info("TEST 2: Scaled Train Features Are Centered")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)
    scaled = apply_metadata_scaler(train_df, METADATA_COLS, scaler)

    for col in METADATA_COLS:
        median = scaled[col].median()
        logger.info(f"  {col:25s}: median={median:7.4f}, std={scaled[col].std():.4f}")
        assert abs(median) < 1e-6, f"{col}: median {median} != 0"

    logger.info("✓ PASSED: All scaled train features have median 0\n")
    return True


def test_no_nan_or_inf():
    """Test 3: No NaN or Inf in scaled output for finite input."""
    logger.info("=" * 70)
    logger.info("TEST 3: No NaN or Inf in Output")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)
    test_df = create_synthetic_metadata(n_samples=100, seed=123)

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)

    for name, df in [("train", train_df), ("test", test_df)]:
        values = apply_metadata_scaler(df, METADATA_COLS, scaler)[METADATA_COLS].values
        logger.info(f"  {name} scaled shape: {values.shape}")
        assert np.isfinite(values).all(), f"{name} scaled contains NaN/Inf"

    logger.info("✓ PASSED: No NaN or Inf in any scaled data\n")
    return True


def test_deterministic_scaling():
    """Test 4: Scaler is deterministic (same input -> same output)."""
    logger.info("=" * 70)
    logger.info("TEST 4: Deterministic Scaling")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)
    test_df = create_synthetic_metadata(n_samples=100, seed=123).head(50)

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)

    out1 = apply_metadata_scaler(test_df, METADATA_COLS, scaler)
    out2 = apply_metadata_scaler(test_df, METADATA_COLS, scaler)

    pd.testing.assert_frame_equal(out1, out2)

    logger.info("✓ PASSED: Scaler is deterministic\n")
    return True


def test_scaler_persistence():
    """Test 5: Saved metadata_scaler.pkl reproduces identical output."""
    logger.info("=" * 70)
    logger.info("TEST 5: Scaler Persistence (Save/Load)")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)
    test_df = create_synthetic_metadata(n_samples=100, seed=123).head(50)

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)
        scaler_path = Path(tmpdir) / "metadata_scaler.pkl"
        assert scaler_path.exists(), f"Scaler not saved to {scaler_path}"
        logger.info(f"  Saved scaler to {scaler_path}")

        with open(scaler_path, "rb") as f:
            scaler_reloaded = pickle.load(f)

    out_original = apply_metadata_scaler(test_df, METADATA_COLS, scaler)
    out_reloaded = apply_metadata_scaler(test_df, METADATA_COLS, scaler_reloaded)

    pd.testing.assert_frame_equal(out_original, out_reloaded)

    logger.info("✓ PASSED: Save/Load produces identical results\n")
    return True


def test_skips_missing_and_non_numeric():
    """Test 6: Missing / non-numeric columns are skipped, others untouched."""
    logger.info("=" * 70)
    logger.info("TEST 6: Missing and Non-Numeric Columns Skipped")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)
    feature_cols = METADATA_COLS + ["emojis_in_text", "does_not_exist"]

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = fit_metadata_scaler(train_df, feature_cols, tmpdir)

    assert list(scaler.feature_names_in_) == METADATA_COLS, \
        f"Scaler fit on unexpected columns: {list(scaler.feature_names_in_)}"
    logger.info(f"  Scaler fit on {len(scaler.feature_names_in_)} numeric columns")

    scaled = apply_metadata_scaler(train_df, feature_cols, scaler)
    pd.testing.assert_series_equal(scaled["emojis_in_text"], train_df["emojis_in_text"])
    pd.testing.assert_series_equal(scaled["misinformation"], train_df["misinformation"])

    logger.info("✓ PASSED: Non-metadata columns pass through unchanged\n")
    return True


def test_input_not_mutated():
    """Test 7: apply_metadata_scaler returns a copy with the same shape."""
    logger.info("=" * 70)
    logger.info("TEST 7: Input Not Mutated, Shape Preserved")
    logger.info("=" * 70)

    train_df = create_synthetic_metadata(n_samples=500)
    original = train_df.copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        scaler = _fit(train_df, tmpdir)
    scaled = apply_metadata_scaler(train_df, METADATA_COLS, scaler)

    pd.testing.assert_frame_equal(train_df, original)
    assert scaled.shape == train_df.shape, \
        f"Expected shape {train_df.shape}, got {scaled.shape}"
    logger.info(f"  Output shape: {scaled.shape}")

    logger.info("✓ PASSED: Input unchanged and shape preserved\n")
    return True


def main():
    """Run all verification tests."""
    logger.info("\n" + "=" * 70)
    logger.info("METADATA FEATURE SCALING - VERIFICATION TESTS")
    logger.info("=" * 70 + "\n")

    tests = [
        ("Train-Only Fitting", test_train_only_fitting),
        ("Scaled Train Features Centered", test_train_features_centered),
        ("No NaN or Inf in Output", test_no_nan_or_inf),
        ("Deterministic Scaling", test_deterministic_scaling),
        ("Scaler Persistence (Save/Load)", test_scaler_persistence),
        ("Missing and Non-Numeric Columns Skipped", test_skips_missing_and_non_numeric),
        ("Input Not Mutated, Shape Preserved", test_input_not_mutated),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"✗ FAILED: {test_name}")
            logger.error(f"  Error: {e}\n")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))

    # Summary
    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {test_name}")

    logger.info(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        logger.info("\n🎉 ALL TESTS PASSED! Metadata scaling is working correctly.\n")
        return 0
    else:
        logger.error(f"\n⚠ {total - passed} test(s) failed. Please review the errors above.\n")
        return 1


if __name__ == "__main__":
    exit(main())
