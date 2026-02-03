"""
Unit tests for Data Pipeline module.
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

from src.data.pipeline import DataPipeline, DataValidationError


class TestDataPipeline:
    """Test suite for DataPipeline class."""

    @pytest.fixture
    def pipeline(self, tmp_path):
        """Create DataPipeline instance with temp directories."""
        return DataPipeline(
            cache_dir=str(tmp_path / "cache"),
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed")
        )

    @pytest.fixture
    def sample_ohlcv(self):
        """Create sample OHLCV data."""
        np.random.seed(42)
        n = 100

        dates = pd.date_range(start='2023-01-01', periods=n, freq='H')
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)

        return pd.DataFrame({
            'open': close + np.random.randn(n) * 0.1,
            'high': close + np.abs(np.random.randn(n) * 0.3),
            'low': close - np.abs(np.random.randn(n) * 0.3),
            'close': close,
            'volume': np.random.randint(1000, 10000, n)
        }, index=dates)

    def test_init_creates_directories(self, pipeline):
        """Test that initialization creates required directories."""
        assert pipeline.cache_dir.exists()
        assert pipeline.raw_dir.exists()
        assert pipeline.processed_dir.exists()

    def test_generate_sample_data(self, pipeline):
        """Test sample data generation."""
        start = datetime(2023, 1, 1)
        end = datetime(2023, 6, 1)

        df = pipeline._generate_sample_data('EURUSD', 'H1', start, end)

        assert len(df) > 0
        assert 'open' in df.columns
        assert 'high' in df.columns
        assert 'low' in df.columns
        assert 'close' in df.columns
        assert 'volume' in df.columns

        # Check OHLCV consistency
        assert (df['high'] >= df['low']).all()
        assert (df['high'] >= df['open']).all()
        assert (df['high'] >= df['close']).all()
        assert (df['low'] <= df['open']).all()
        assert (df['low'] <= df['close']).all()

    def test_clean_data_removes_duplicates(self, pipeline, sample_ohlcv):
        """Test that cleaning removes duplicate rows."""
        # Add duplicates
        df_with_dups = pd.concat([sample_ohlcv, sample_ohlcv.iloc[:5]])

        cleaned = pipeline.clean_data(df_with_dups)

        assert len(cleaned) == len(sample_ohlcv)

    def test_clean_data_handles_missing(self, pipeline, sample_ohlcv):
        """Test that cleaning handles missing values."""
        # Add missing values
        df_with_nan = sample_ohlcv.copy()
        df_with_nan.loc[df_with_nan.index[10:15], 'close'] = np.nan

        cleaned = pipeline.clean_data(df_with_nan)

        assert not cleaned['close'].isna().any()

    def test_clean_data_fixes_ohlcv_consistency(self, pipeline, sample_ohlcv):
        """Test that cleaning fixes OHLCV consistency issues."""
        # Create inconsistent data
        df_inconsistent = sample_ohlcv.copy()
        df_inconsistent.loc[df_inconsistent.index[5], 'high'] = df_inconsistent.loc[df_inconsistent.index[5], 'low'] - 1

        cleaned = pipeline.clean_data(df_inconsistent)

        assert (cleaned['high'] >= cleaned['low']).all()

    def test_validate_ohlcv_raises_on_empty(self, pipeline):
        """Test that validation raises error on empty data."""
        empty_df = pd.DataFrame()

        with pytest.raises(DataValidationError):
            pipeline._validate_ohlcv(empty_df, 'TEST')

    def test_validate_ohlcv_raises_on_missing_columns(self, pipeline):
        """Test that validation raises error on missing columns."""
        df = pd.DataFrame({'open': [1, 2, 3], 'close': [1, 2, 3]})

        with pytest.raises(DataValidationError):
            pipeline._validate_ohlcv(df, 'TEST')

    def test_validate_ohlcv_raises_on_negative_prices(self, pipeline):
        """Test that validation raises error on negative prices."""
        df = pd.DataFrame({
            'open': [1, -1, 3],
            'high': [2, 2, 4],
            'low': [0.5, -2, 2],
            'close': [1.5, 1, 3]
        })

        with pytest.raises(DataValidationError):
            pipeline._validate_ohlcv(df, 'TEST')

    def test_save_and_load_processed_data(self, pipeline, sample_ohlcv):
        """Test saving and loading processed data."""
        # Save
        filepath = pipeline.save_processed_data(sample_ohlcv, 'EURUSD', 'H1', 'test')

        assert filepath.exists()

        # Load
        loaded = pipeline.load_processed_data('EURUSD', 'H1', 'test')

        pd.testing.assert_frame_equal(sample_ohlcv, loaded)

    def test_get_data_summary(self, pipeline, sample_ohlcv):
        """Test data summary generation."""
        summary = pipeline.get_data_summary(sample_ohlcv)

        assert 'rows' in summary
        assert summary['rows'] == len(sample_ohlcv)
        assert 'start_date' in summary
        assert 'end_date' in summary
        assert 'price_range' in summary
        assert 'returns_stats' in summary

    def test_cache_functionality(self, pipeline, sample_ohlcv):
        """Test caching mechanism."""
        cache_key = "test_cache"

        # Save to cache
        pipeline._save_to_cache(cache_key, sample_ohlcv)

        # Load from cache
        loaded = pipeline._load_from_cache(cache_key)

        assert loaded is not None
        pd.testing.assert_frame_equal(sample_ohlcv.reset_index(drop=True), loaded.reset_index(drop=True))

    def test_cache_expired(self, pipeline, sample_ohlcv):
        """Test that expired cache returns None."""
        pipeline.cache_expiry_hours = 0  # Expire immediately

        cache_key = "test_expired"
        pipeline._save_to_cache(cache_key, sample_ohlcv)

        # Should return None due to expiry
        import time
        time.sleep(0.1)

        loaded = pipeline._load_from_cache(cache_key)
        assert loaded is None
