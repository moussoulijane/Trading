"""
Label Generation Module
=======================

Creates target labels for supervised learning models.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class LabelGenerator:
    """
    Generate labels for trading ML models.

    Supports:
    - Classification labels (BUY/SELL/HOLD)
    - Regression labels (future returns)
    - Triple barrier method
    - Fixed horizon returns
    """

    @staticmethod
    def classification_labels(
        df: pd.DataFrame,
        lookahead: int = 5,
        threshold: float = 0.001,
        column: str = 'close'
    ) -> pd.Series:
        """
        Generate classification labels based on future returns.

        Args:
            df: OHLCV DataFrame
            lookahead: Number of periods to look ahead
            threshold: Return threshold for BUY/SELL signals
            column: Price column to use

        Returns:
            Series with labels: 1 (BUY), -1 (SELL), 0 (HOLD)

        Important:
            This introduces lookahead bias - use only for labeling,
            never in live features!
        """
        future_return = df[column].shift(-lookahead) / df[column] - 1

        labels = pd.Series(0, index=df.index, name='signal')
        labels[future_return > threshold] = 1   # BUY
        labels[future_return < -threshold] = -1  # SELL

        # Set last 'lookahead' rows to NaN (no future data)
        labels.iloc[-lookahead:] = np.nan

        label_counts = labels.value_counts()
        logger.info(f"Generated labels - BUY: {label_counts.get(1, 0)}, "
                   f"SELL: {label_counts.get(-1, 0)}, HOLD: {label_counts.get(0, 0)}")

        return labels

    @staticmethod
    def regression_labels(
        df: pd.DataFrame,
        lookahead: int = 5,
        column: str = 'close'
    ) -> pd.Series:
        """
        Generate regression labels (future returns).

        Args:
            df: OHLCV DataFrame
            lookahead: Number of periods to look ahead
            column: Price column to use

        Returns:
            Series with future returns
        """
        future_return = df[column].shift(-lookahead) / df[column] - 1
        future_return.name = 'future_return'

        # Set last 'lookahead' rows to NaN
        future_return.iloc[-lookahead:] = np.nan

        logger.info(f"Generated regression labels - Mean: {future_return.mean():.6f}, "
                   f"Std: {future_return.std():.6f}")

        return future_return

    @staticmethod
    def triple_barrier_labels(
        df: pd.DataFrame,
        tp_pct: float = 0.01,
        sl_pct: float = 0.01,
        max_holding: int = 20,
        column: str = 'close'
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Generate labels using triple barrier method.

        Three exit conditions:
        1. Take profit (upper barrier)
        2. Stop loss (lower barrier)
        3. Maximum holding period (vertical barrier)

        Args:
            df: OHLCV DataFrame
            tp_pct: Take profit percentage
            sl_pct: Stop loss percentage
            max_holding: Maximum holding periods
            column: Price column to use

        Returns:
            Tuple of (labels, holding_periods)
            Labels: 1 (TP hit), -1 (SL hit), 0 (time exit)
        """
        prices = df[column].values
        n = len(prices)

        labels = np.zeros(n)
        holding_periods = np.zeros(n)

        for i in range(n - max_holding):
            entry_price = prices[i]
            tp_price = entry_price * (1 + tp_pct)
            sl_price = entry_price * (1 - sl_pct)

            # Check future prices
            for j in range(1, max_holding + 1):
                future_price = prices[i + j]

                if future_price >= tp_price:
                    labels[i] = 1  # Take profit hit
                    holding_periods[i] = j
                    break
                elif future_price <= sl_price:
                    labels[i] = -1  # Stop loss hit
                    holding_periods[i] = j
                    break
            else:
                # Time exit
                labels[i] = 0
                holding_periods[i] = max_holding

        # Set last rows to NaN
        labels[-max_holding:] = np.nan
        holding_periods[-max_holding:] = np.nan

        labels_series = pd.Series(labels, index=df.index, name='signal')
        holding_series = pd.Series(holding_periods, index=df.index, name='holding_period')

        # Log statistics
        valid_labels = labels_series.dropna()
        logger.info(f"Triple barrier labels - TP: {(valid_labels == 1).sum()}, "
                   f"SL: {(valid_labels == -1).sum()}, Time: {(valid_labels == 0).sum()}")
        logger.info(f"Average holding period: {holding_series.dropna().mean():.1f}")

        return labels_series, holding_series

    @staticmethod
    def atr_based_labels(
        df: pd.DataFrame,
        atr_tp_mult: float = 2.0,
        atr_sl_mult: float = 1.5,
        max_holding: int = 20,
        atr_period: int = 14
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Generate labels using ATR-based barriers.

        Dynamic take profit and stop loss based on ATR.

        Args:
            df: OHLCV DataFrame (must have high, low, close)
            atr_tp_mult: ATR multiplier for take profit
            atr_sl_mult: ATR multiplier for stop loss
            max_holding: Maximum holding periods
            atr_period: ATR calculation period

        Returns:
            Tuple of (labels, holding_periods)
        """
        from .indicators import TechnicalIndicators

        atr = TechnicalIndicators.atr(
            df['high'], df['low'], df['close'], atr_period
        )

        prices = df['close'].values
        atr_values = atr.values
        n = len(prices)

        labels = np.zeros(n)
        holding_periods = np.zeros(n)

        for i in range(atr_period, n - max_holding):
            entry_price = prices[i]
            current_atr = atr_values[i]

            tp_price = entry_price + (current_atr * atr_tp_mult)
            sl_price = entry_price - (current_atr * atr_sl_mult)

            for j in range(1, max_holding + 1):
                future_price = prices[i + j]

                if future_price >= tp_price:
                    labels[i] = 1
                    holding_periods[i] = j
                    break
                elif future_price <= sl_price:
                    labels[i] = -1
                    holding_periods[i] = j
                    break
            else:
                labels[i] = 0
                holding_periods[i] = max_holding

        # Handle edges
        labels[:atr_period] = np.nan
        labels[-max_holding:] = np.nan
        holding_periods[:atr_period] = np.nan
        holding_periods[-max_holding:] = np.nan

        return (
            pd.Series(labels, index=df.index, name='signal'),
            pd.Series(holding_periods, index=df.index, name='holding_period')
        )

    @staticmethod
    def binary_labels(
        df: pd.DataFrame,
        lookahead: int = 1,
        column: str = 'close'
    ) -> pd.Series:
        """
        Generate simple binary labels (up/down).

        Args:
            df: OHLCV DataFrame
            lookahead: Number of periods to look ahead
            column: Price column to use

        Returns:
            Series with labels: 1 (price up), 0 (price down)
        """
        future_return = df[column].shift(-lookahead) / df[column] - 1
        labels = (future_return > 0).astype(int)
        labels.iloc[-lookahead:] = np.nan
        labels.name = 'direction'

        return labels

    @staticmethod
    def volatility_regime_labels(
        df: pd.DataFrame,
        vol_period: int = 20,
        low_percentile: float = 33,
        high_percentile: float = 67
    ) -> pd.Series:
        """
        Generate volatility regime labels.

        Args:
            df: OHLCV DataFrame
            vol_period: Volatility calculation period
            low_percentile: Percentile for low volatility
            high_percentile: Percentile for high volatility

        Returns:
            Series with labels: 0 (low vol), 1 (normal vol), 2 (high vol)
        """
        returns = df['close'].pct_change()
        volatility = returns.rolling(vol_period).std()

        # Calculate percentiles
        low_thresh = volatility.quantile(low_percentile / 100)
        high_thresh = volatility.quantile(high_percentile / 100)

        labels = pd.Series(1, index=df.index, name='vol_regime')  # Default: normal
        labels[volatility < low_thresh] = 0   # Low volatility
        labels[volatility > high_thresh] = 2  # High volatility

        return labels

    @staticmethod
    def trend_labels(
        df: pd.DataFrame,
        short_period: int = 10,
        long_period: int = 50,
        adx_threshold: float = 25
    ) -> pd.Series:
        """
        Generate trend labels based on moving averages and ADX.

        Args:
            df: OHLCV DataFrame
            short_period: Short MA period
            long_period: Long MA period
            adx_threshold: ADX threshold for trend strength

        Returns:
            Series with labels: 1 (uptrend), -1 (downtrend), 0 (ranging)
        """
        from .indicators import TechnicalIndicators

        close = df['close']
        short_ma = TechnicalIndicators.ema(close, short_period)
        long_ma = TechnicalIndicators.ema(close, long_period)

        adx, _, _ = TechnicalIndicators.adx(
            df['high'], df['low'], df['close'], 14
        )

        labels = pd.Series(0, index=df.index, name='trend')

        # Uptrend: short MA above long MA with strong ADX
        uptrend = (short_ma > long_ma) & (adx > adx_threshold)
        labels[uptrend] = 1

        # Downtrend: short MA below long MA with strong ADX
        downtrend = (short_ma < long_ma) & (adx > adx_threshold)
        labels[downtrend] = -1

        return labels
