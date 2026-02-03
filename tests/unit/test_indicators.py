"""
Unit tests for Technical Indicators module.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.indicators import TechnicalIndicators


class TestTechnicalIndicators:
    """Test suite for TechnicalIndicators class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample price data for testing."""
        np.random.seed(42)
        n = 100

        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n) * 0.3)
        low = close - np.abs(np.random.randn(n) * 0.3)
        open_ = close + np.random.randn(n) * 0.2
        volume = np.random.randint(1000, 10000, n)

        return pd.DataFrame({
            'open': open_,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })

    def test_sma(self, sample_data):
        """Test Simple Moving Average calculation."""
        close = sample_data['close']
        sma = TechnicalIndicators.sma(close, 20)

        assert len(sma) == len(close)
        assert not sma.isna().all()

        # Manual verification for last value
        expected = close.iloc[-20:].mean()
        assert abs(sma.iloc[-1] - expected) < 0.01

    def test_ema(self, sample_data):
        """Test Exponential Moving Average calculation."""
        close = sample_data['close']
        ema = TechnicalIndicators.ema(close, 20)

        assert len(ema) == len(close)
        assert not ema.isna().all()

        # EMA should be different from SMA
        sma = TechnicalIndicators.sma(close, 20)
        assert not np.allclose(ema.values, sma.values)

    def test_rsi(self, sample_data):
        """Test RSI calculation."""
        close = sample_data['close']
        rsi = TechnicalIndicators.rsi(close, 14)

        assert len(rsi) == len(close)

        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all() and (valid_rsi <= 100).all()

    def test_macd(self, sample_data):
        """Test MACD calculation."""
        close = sample_data['close']
        macd, signal, hist = TechnicalIndicators.macd(close, 12, 26, 9)

        assert len(macd) == len(close)
        assert len(signal) == len(close)
        assert len(hist) == len(close)

        # Histogram should equal MACD - Signal
        np.testing.assert_array_almost_equal(
            hist.values,
            (macd - signal).values
        )

    def test_atr(self, sample_data):
        """Test ATR calculation."""
        atr = TechnicalIndicators.atr(
            sample_data['high'],
            sample_data['low'],
            sample_data['close'],
            14
        )

        assert len(atr) == len(sample_data)

        # ATR should be positive
        valid_atr = atr.dropna()
        assert (valid_atr > 0).all()

    def test_bollinger_bands(self, sample_data):
        """Test Bollinger Bands calculation."""
        close = sample_data['close']
        upper, middle, lower = TechnicalIndicators.bollinger_bands(close, 20, 2.0)

        assert len(upper) == len(close)
        assert len(middle) == len(close)
        assert len(lower) == len(close)

        # Upper should be above middle, middle above lower
        valid_idx = ~(upper.isna() | middle.isna() | lower.isna())
        assert (upper[valid_idx] >= middle[valid_idx]).all()
        assert (middle[valid_idx] >= lower[valid_idx]).all()

    def test_stochastic(self, sample_data):
        """Test Stochastic Oscillator calculation."""
        stoch_k, stoch_d = TechnicalIndicators.stochastic(
            sample_data['high'],
            sample_data['low'],
            sample_data['close'],
            14, 3
        )

        assert len(stoch_k) == len(sample_data)
        assert len(stoch_d) == len(sample_data)

        # Stochastic should be between 0 and 100
        assert (stoch_k >= 0).all() and (stoch_k <= 100).all()
        assert (stoch_d >= 0).all() and (stoch_d <= 100).all()

    def test_adx(self, sample_data):
        """Test ADX calculation."""
        adx, plus_di, minus_di = TechnicalIndicators.adx(
            sample_data['high'],
            sample_data['low'],
            sample_data['close'],
            14
        )

        assert len(adx) == len(sample_data)
        assert len(plus_di) == len(sample_data)
        assert len(minus_di) == len(sample_data)

        # ADX should be non-negative
        valid_adx = adx.dropna()
        assert (valid_adx >= 0).all()

    def test_obv(self, sample_data):
        """Test On-Balance Volume calculation."""
        obv = TechnicalIndicators.obv(
            sample_data['close'],
            sample_data['volume']
        )

        assert len(obv) == len(sample_data)

    def test_detect_candlestick_patterns(self, sample_data):
        """Test candlestick pattern detection."""
        patterns = TechnicalIndicators.detect_candlestick_patterns(
            sample_data['open'],
            sample_data['high'],
            sample_data['low'],
            sample_data['close']
        )

        assert 'doji' in patterns.columns
        assert 'hammer' in patterns.columns
        assert 'bullish_engulfing' in patterns.columns

        # Patterns should be integer values
        for col in patterns.columns:
            assert patterns[col].dtype in [np.int64, np.int32, int]


class TestIndicatorEdgeCases:
    """Test edge cases for indicators."""

    def test_empty_series(self):
        """Test handling of empty series."""
        empty = pd.Series([], dtype=float)

        sma = TechnicalIndicators.sma(empty, 20)
        assert len(sma) == 0

    def test_short_series(self):
        """Test handling of series shorter than period."""
        short = pd.Series([1.0, 2.0, 3.0])

        sma = TechnicalIndicators.sma(short, 20)
        # Should handle gracefully without error
        assert len(sma) == 3

    def test_constant_values(self):
        """Test handling of constant price series."""
        constant = pd.Series([100.0] * 50)

        # RSI of constant series should be 50 (neutral)
        rsi = TechnicalIndicators.rsi(constant, 14)
        assert rsi.iloc[-1] == 50

        # ATR of constant series should be 0
        atr = TechnicalIndicators.atr(constant, constant, constant, 14)
        assert atr.iloc[-1] == 0
