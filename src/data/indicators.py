"""
Technical Indicators Module
===========================

Comprehensive library of technical indicators for trading analysis.
All calculations are vectorized for performance.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class TechnicalIndicators:
    """
    Technical indicators library with vectorized implementations.

    Supports:
    - Trend indicators (EMA, SMA, MACD, ADX)
    - Momentum indicators (RSI, Stochastic, Williams %R)
    - Volatility indicators (ATR, Bollinger Bands, Keltner Channels)
    - Volume indicators (OBV, Volume MA)
    - Pattern detection (basic candlestick patterns)
    """

    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """
        Simple Moving Average.

        Args:
            series: Price series
            period: Number of periods

        Returns:
            SMA series
        """
        return series.rolling(window=period, min_periods=1).mean()

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """
        Exponential Moving Average.

        Args:
            series: Price series
            period: Number of periods

        Returns:
            EMA series
        """
        return series.ewm(span=period, adjust=False, min_periods=1).mean()

    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index.

        Args:
            series: Price series (typically close)
            period: RSI period (default 14)

        Returns:
            RSI series (0-100)
        """
        delta = series.diff()

        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        return rsi.fillna(50)  # Neutral value for initial periods

    @staticmethod
    def macd(
        series: pd.Series,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Moving Average Convergence Divergence.

        Args:
            series: Price series (typically close)
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period

        Returns:
            Tuple of (MACD line, Signal line, Histogram)
        """
        fast_ema = TechnicalIndicators.ema(series, fast_period)
        slow_ema = TechnicalIndicators.ema(series, slow_period)

        macd_line = fast_ema - slow_ema
        signal_line = TechnicalIndicators.ema(macd_line, signal_period)
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    @staticmethod
    def atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Average True Range.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: ATR period

        Returns:
            ATR series
        """
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = true_range.ewm(span=period, adjust=False, min_periods=period).mean()

        return atr

    @staticmethod
    def bollinger_bands(
        series: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands.

        Args:
            series: Price series (typically close)
            period: Moving average period
            std_dev: Number of standard deviations

        Returns:
            Tuple of (Upper band, Middle band, Lower band)
        """
        middle = TechnicalIndicators.sma(series, period)
        std = series.rolling(window=period, min_periods=1).std()

        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)

        return upper, middle, lower

    @staticmethod
    def stochastic(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        k_period: int = 14,
        d_period: int = 3
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            k_period: %K period
            d_period: %D period (smoothing)

        Returns:
            Tuple of (%K, %D)
        """
        lowest_low = low.rolling(window=k_period, min_periods=1).min()
        highest_high = high.rolling(window=k_period, min_periods=1).max()

        # Avoid division by zero
        range_hl = (highest_high - lowest_low).replace(0, np.nan)

        stoch_k = 100 * (close - lowest_low) / range_hl
        stoch_k = stoch_k.fillna(50)  # Neutral value

        stoch_d = TechnicalIndicators.sma(stoch_k, d_period)

        return stoch_k, stoch_d

    @staticmethod
    def williams_r(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Williams %R.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: Lookback period

        Returns:
            Williams %R series (-100 to 0)
        """
        highest_high = high.rolling(window=period, min_periods=1).max()
        lowest_low = low.rolling(window=period, min_periods=1).min()

        range_hl = (highest_high - lowest_low).replace(0, np.nan)

        wr = -100 * (highest_high - close) / range_hl

        return wr.fillna(-50)

    @staticmethod
    def adx(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Average Directional Index.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: ADX period

        Returns:
            Tuple of (ADX, +DI, -DI)
        """
        # True Range
        atr = TechnicalIndicators.atr(high, low, close, period)

        # Directional Movement
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)

        # Smoothed DM
        plus_dm_smooth = plus_dm.ewm(span=period, adjust=False).mean()
        minus_dm_smooth = minus_dm.ewm(span=period, adjust=False).mean()

        # Directional Indicators
        plus_di = 100 * plus_dm_smooth / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm_smooth / atr.replace(0, np.nan)

        # Fill NaN with neutral values
        plus_di = plus_di.fillna(0)
        minus_di = minus_di.fillna(0)

        # DX and ADX
        di_diff = (plus_di - minus_di).abs()
        di_sum = (plus_di + minus_di).replace(0, np.nan)

        dx = 100 * di_diff / di_sum
        dx = dx.fillna(0)

        adx = dx.ewm(span=period, adjust=False).mean()

        return adx, plus_di, minus_di

    @staticmethod
    def keltner_channels(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        ema_period: int = 20,
        atr_period: int = 10,
        atr_multiplier: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Keltner Channels.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            ema_period: EMA period for middle line
            atr_period: ATR period
            atr_multiplier: ATR multiplier for bands

        Returns:
            Tuple of (Upper channel, Middle channel, Lower channel)
        """
        middle = TechnicalIndicators.ema(close, ema_period)
        atr = TechnicalIndicators.atr(high, low, close, atr_period)

        upper = middle + (atr_multiplier * atr)
        lower = middle - (atr_multiplier * atr)

        return upper, middle, lower

    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        On-Balance Volume.

        Args:
            close: Close prices
            volume: Volume

        Returns:
            OBV series
        """
        direction = np.sign(close.diff())
        direction.iloc[0] = 0

        obv = (direction * volume).cumsum()

        return obv

    @staticmethod
    def vwap(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series
    ) -> pd.Series:
        """
        Volume Weighted Average Price (intraday).

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            volume: Volume

        Returns:
            VWAP series
        """
        typical_price = (high + low + close) / 3
        cumulative_tp_volume = (typical_price * volume).cumsum()
        cumulative_volume = volume.cumsum()

        vwap = cumulative_tp_volume / cumulative_volume.replace(0, np.nan)

        return vwap

    @staticmethod
    def pivot_points(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series
    ) -> pd.DataFrame:
        """
        Calculate pivot points (standard method).

        Args:
            high: Previous period high
            low: Previous period low
            close: Previous period close

        Returns:
            DataFrame with PP, R1, R2, R3, S1, S2, S3
        """
        pp = (high + low + close) / 3

        r1 = (2 * pp) - low
        s1 = (2 * pp) - high

        r2 = pp + (high - low)
        s2 = pp - (high - low)

        r3 = high + 2 * (pp - low)
        s3 = low - 2 * (high - pp)

        return pd.DataFrame({
            'PP': pp,
            'R1': r1, 'R2': r2, 'R3': r3,
            'S1': s1, 'S2': s2, 'S3': s3
        })

    @staticmethod
    def detect_candlestick_patterns(
        open_: pd.Series,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series
    ) -> pd.DataFrame:
        """
        Detect basic candlestick patterns.

        Args:
            open_: Open prices
            high: High prices
            low: Low prices
            close: Close prices

        Returns:
            DataFrame with pattern signals (1 = bullish, -1 = bearish, 0 = none)
        """
        body = close - open_
        body_abs = body.abs()
        upper_shadow = high - pd.concat([open_, close], axis=1).max(axis=1)
        lower_shadow = pd.concat([open_, close], axis=1).min(axis=1) - low
        total_range = high - low

        # Doji: very small body
        avg_body = body_abs.rolling(20).mean()
        doji = (body_abs < avg_body * 0.1).astype(int)

        # Hammer: small body at top, long lower shadow (bullish)
        hammer = (
            (lower_shadow > body_abs * 2) &
            (upper_shadow < body_abs * 0.5) &
            (body > 0)
        ).astype(int)

        # Inverted Hammer (shooting star if bearish context)
        inverted_hammer = (
            (upper_shadow > body_abs * 2) &
            (lower_shadow < body_abs * 0.5)
        ).astype(int)

        # Bullish Engulfing
        prev_body = body.shift(1)
        bullish_engulfing = (
            (prev_body < 0) &  # Previous was bearish
            (body > 0) &  # Current is bullish
            (open_ < close.shift(1)) &  # Current open below prev close
            (close > open_.shift(1))  # Current close above prev open
        ).astype(int)

        # Bearish Engulfing
        bearish_engulfing = (
            (prev_body > 0) &  # Previous was bullish
            (body < 0) &  # Current is bearish
            (open_ > close.shift(1)) &  # Current open above prev close
            (close < open_.shift(1))  # Current close below prev open
        ).astype(int) * -1

        return pd.DataFrame({
            'doji': doji,
            'hammer': hammer,
            'inverted_hammer': inverted_hammer,
            'bullish_engulfing': bullish_engulfing,
            'bearish_engulfing': bearish_engulfing
        })

    @staticmethod
    def momentum(series: pd.Series, period: int = 10) -> pd.Series:
        """
        Price Momentum.

        Args:
            series: Price series
            period: Lookback period

        Returns:
            Momentum series
        """
        return series - series.shift(period)

    @staticmethod
    def roc(series: pd.Series, period: int = 10) -> pd.Series:
        """
        Rate of Change.

        Args:
            series: Price series
            period: Lookback period

        Returns:
            ROC series (percentage)
        """
        return ((series - series.shift(period)) / series.shift(period)) * 100

    @staticmethod
    def cci(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 20
    ) -> pd.Series:
        """
        Commodity Channel Index.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: CCI period

        Returns:
            CCI series
        """
        typical_price = (high + low + close) / 3
        sma_tp = TechnicalIndicators.sma(typical_price, period)

        mean_deviation = typical_price.rolling(window=period).apply(
            lambda x: np.abs(x - x.mean()).mean()
        )

        cci = (typical_price - sma_tp) / (0.015 * mean_deviation)

        return cci.fillna(0)

    @staticmethod
    def mfi(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Money Flow Index.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            volume: Volume
            period: MFI period

        Returns:
            MFI series (0-100)
        """
        typical_price = (high + low + close) / 3
        raw_money_flow = typical_price * volume

        # Positive and negative money flow
        tp_change = typical_price.diff()
        positive_flow = raw_money_flow.where(tp_change > 0, 0)
        negative_flow = raw_money_flow.where(tp_change < 0, 0)

        positive_mf = positive_flow.rolling(window=period).sum()
        negative_mf = negative_flow.rolling(window=period).sum()

        mfi = 100 - (100 / (1 + positive_mf / negative_mf.replace(0, np.nan)))

        return mfi.fillna(50)

    @staticmethod
    def ichimoku(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        tenkan_period: int = 9,
        kijun_period: int = 26,
        senkou_b_period: int = 52
    ) -> pd.DataFrame:
        """
        Ichimoku Cloud.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            tenkan_period: Tenkan-sen period
            kijun_period: Kijun-sen period
            senkou_b_period: Senkou Span B period

        Returns:
            DataFrame with Ichimoku components
        """
        # Tenkan-sen (Conversion Line)
        tenkan_high = high.rolling(window=tenkan_period).max()
        tenkan_low = low.rolling(window=tenkan_period).min()
        tenkan_sen = (tenkan_high + tenkan_low) / 2

        # Kijun-sen (Base Line)
        kijun_high = high.rolling(window=kijun_period).max()
        kijun_low = low.rolling(window=kijun_period).min()
        kijun_sen = (kijun_high + kijun_low) / 2

        # Senkou Span A (Leading Span A) - shifted forward
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(kijun_period)

        # Senkou Span B (Leading Span B) - shifted forward
        senkou_b_high = high.rolling(window=senkou_b_period).max()
        senkou_b_low = low.rolling(window=senkou_b_period).min()
        senkou_span_b = ((senkou_b_high + senkou_b_low) / 2).shift(kijun_period)

        # Chikou Span (Lagging Span) - shifted backward
        chikou_span = close.shift(-kijun_period)

        return pd.DataFrame({
            'tenkan_sen': tenkan_sen,
            'kijun_sen': kijun_sen,
            'senkou_span_a': senkou_span_a,
            'senkou_span_b': senkou_span_b,
            'chikou_span': chikou_span
        })
