"""
Baseline Trading Strategies
===========================

Classic rule-based strategies for benchmarking.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from loguru import logger

from .base import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    """
    Mean Reversion Strategy using RSI and Bollinger Bands.

    Entry Conditions:
    - LONG: RSI < oversold_level AND price below lower BB
    - SHORT: RSI > overbought_level AND price above upper BB

    Exit Conditions:
    - LONG exit: RSI > exit_level OR price above middle BB
    - SHORT exit: RSI < (100 - exit_level) OR price below middle BB

    Stop Loss: Based on ATR multiplier
    """

    def __init__(
        self,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        rsi_exit_level: float = 50.0,
        bb_period: int = 20,
        bb_std: float = 2.0,
        atr_sl_multiplier: float = 2.0,
        risk_reward: float = 2.0
    ):
        """
        Initialize Mean Reversion Strategy.

        Args:
            rsi_period: RSI calculation period
            rsi_oversold: RSI oversold threshold
            rsi_overbought: RSI overbought threshold
            rsi_exit_level: RSI level for exit
            bb_period: Bollinger Bands period
            bb_std: Bollinger Bands standard deviations
            atr_sl_multiplier: ATR multiplier for stop loss
            risk_reward: Risk-reward ratio for take profit
        """
        super().__init__(
            name="MeanReversion",
            rsi_period=rsi_period,
            rsi_oversold=rsi_oversold,
            rsi_overbought=rsi_overbought,
            rsi_exit_level=rsi_exit_level,
            bb_period=bb_period,
            bb_std=bb_std,
            atr_sl_multiplier=atr_sl_multiplier,
            risk_reward=risk_reward
        )

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal."""
        # Need enough bars for indicators
        if bar_idx < max(self.params['rsi_period'], self.params['bb_period']) + 5:
            return 0

        # Get current values
        close = engine.get_feature(bar_idx, 'close')

        # Try to get pre-calculated indicators
        try:
            rsi = engine.get_feature(bar_idx, f"rsi_{self.params['rsi_period']}")
            bb_upper = engine.get_feature(bar_idx, 'bb_upper')
            bb_lower = engine.get_feature(bar_idx, 'bb_lower')
            bb_middle = engine.get_feature(bar_idx, 'bb_middle')
        except (KeyError, AttributeError):
            # Calculate if not pre-calculated
            return self._calculate_signal_manual(engine, bar_idx)

        # Check for existing position
        if engine.has_position():
            pos = engine.get_current_position()

            # Exit conditions
            if pos.direction == 1:  # Long position
                if rsi > self.params['rsi_exit_level'] or close > bb_middle:
                    engine.close_position_signal(bar_idx, 'SIGNAL_EXIT')
            else:  # Short position
                if rsi < (100 - self.params['rsi_exit_level']) or close < bb_middle:
                    engine.close_position_signal(bar_idx, 'SIGNAL_EXIT')

            return 0

        # Entry conditions
        signal = 0

        # Long entry: RSI oversold + price below lower BB
        if rsi < self.params['rsi_oversold'] and close < bb_lower:
            signal = 1
            logger.debug(f"LONG signal: RSI={rsi:.1f}, close={close:.5f}, bb_lower={bb_lower:.5f}")

        # Short entry: RSI overbought + price above upper BB
        elif rsi > self.params['rsi_overbought'] and close > bb_upper:
            signal = -1
            logger.debug(f"SHORT signal: RSI={rsi:.1f}, close={close:.5f}, bb_upper={bb_upper:.5f}")

        return signal

    def _calculate_signal_manual(self, engine: Any, bar_idx: int) -> int:
        """Calculate signal manually if indicators not pre-calculated."""
        from ..data.indicators import TechnicalIndicators

        # Get price history
        n = max(self.params['rsi_period'], self.params['bb_period']) + 10
        start_idx = max(0, bar_idx - n)

        close_series = pd.Series([
            engine.get_feature(i, 'close')
            for i in range(start_idx, bar_idx + 1)
        ])

        if len(close_series) < n:
            return 0

        # Calculate indicators
        rsi = TechnicalIndicators.rsi(close_series, self.params['rsi_period']).iloc[-1]
        bb_upper, bb_middle, bb_lower = TechnicalIndicators.bollinger_bands(
            close_series, self.params['bb_period'], self.params['bb_std']
        )

        close = close_series.iloc[-1]

        # Entry logic
        if rsi < self.params['rsi_oversold'] and close < bb_lower.iloc[-1]:
            return 1
        elif rsi > self.params['rsi_overbought'] and close > bb_upper.iloc[-1]:
            return -1

        return 0

    def calculate_stop_loss(
        self,
        entry_price: float,
        direction: int,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """Calculate ATR-based stop loss."""
        try:
            atr = engine.get_feature(bar_idx, 'atr')
        except (KeyError, AttributeError):
            atr = entry_price * 0.01  # Default to 1% of price

        stop_distance = atr * self.params['atr_sl_multiplier']

        if direction == 1:  # Long
            return entry_price - stop_distance
        else:  # Short
            return entry_price + stop_distance

    def calculate_take_profit(
        self,
        entry_price: float,
        direction: int,
        stop_loss: float,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """Calculate take profit based on risk-reward ratio."""
        stop_distance = abs(entry_price - stop_loss)
        tp_distance = stop_distance * self.params['risk_reward']

        if direction == 1:  # Long
            return entry_price + tp_distance
        else:  # Short
            return entry_price - tp_distance


class TrendFollowingStrategy(BaseStrategy):
    """
    Trend Following Strategy using EMA crossover with ADX filter.

    Entry Conditions:
    - LONG: Fast EMA > Slow EMA AND ADX > threshold
    - SHORT: Fast EMA < Slow EMA AND ADX > threshold

    Exit Conditions:
    - Opposite EMA crossover OR trailing stop hit

    Uses trailing stop loss based on ATR.
    """

    def __init__(
        self,
        fast_ema: int = 10,
        slow_ema: int = 50,
        adx_period: int = 14,
        adx_threshold: float = 25.0,
        atr_period: int = 14,
        trailing_atr_mult: float = 3.0,
        initial_sl_atr_mult: float = 2.0
    ):
        """
        Initialize Trend Following Strategy.

        Args:
            fast_ema: Fast EMA period
            slow_ema: Slow EMA period
            adx_period: ADX calculation period
            adx_threshold: Minimum ADX for trend strength
            atr_period: ATR period
            trailing_atr_mult: ATR multiplier for trailing stop
            initial_sl_atr_mult: ATR multiplier for initial stop
        """
        super().__init__(
            name="TrendFollowing",
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            adx_period=adx_period,
            adx_threshold=adx_threshold,
            atr_period=atr_period,
            trailing_atr_mult=trailing_atr_mult,
            initial_sl_atr_mult=initial_sl_atr_mult
        )

        self.trailing_stop_price = None

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal."""
        # Need enough bars
        min_bars = max(self.params['slow_ema'], self.params['adx_period']) + 5
        if bar_idx < min_bars:
            return 0

        # Get values
        try:
            close = engine.get_feature(bar_idx, 'close')
            high = engine.get_feature(bar_idx, 'high')
            low = engine.get_feature(bar_idx, 'low')
            fast_ema = engine.get_feature(bar_idx, f"ema_{self.params['fast_ema']}")
            slow_ema = engine.get_feature(bar_idx, f"ema_{self.params['slow_ema']}")
            adx = engine.get_feature(bar_idx, 'adx')
            atr = engine.get_feature(bar_idx, 'atr')
        except (KeyError, AttributeError):
            return self._calculate_signal_manual(engine, bar_idx)

        # Previous values for crossover detection
        try:
            prev_fast = engine.get_feature(bar_idx - 1, f"ema_{self.params['fast_ema']}")
            prev_slow = engine.get_feature(bar_idx - 1, f"ema_{self.params['slow_ema']}")
        except (KeyError, AttributeError):
            return 0

        # Check for position management
        if engine.has_position():
            pos = engine.get_current_position()

            # Update trailing stop
            if self.trailing_stop_price is not None:
                trailing_distance = atr * self.params['trailing_atr_mult']

                if pos.direction == 1:  # Long
                    new_stop = close - trailing_distance
                    if new_stop > self.trailing_stop_price:
                        self.trailing_stop_price = new_stop
                        engine.set_stop_loss(new_stop)

                    # Check if trailing stop hit
                    if low <= self.trailing_stop_price:
                        engine.close_position_signal(bar_idx, 'TRAILING_STOP')
                        self.trailing_stop_price = None
                        return 0

                else:  # Short
                    new_stop = close + trailing_distance
                    if new_stop < self.trailing_stop_price:
                        self.trailing_stop_price = new_stop
                        engine.set_stop_loss(new_stop)

                    # Check if trailing stop hit
                    if high >= self.trailing_stop_price:
                        engine.close_position_signal(bar_idx, 'TRAILING_STOP')
                        self.trailing_stop_price = None
                        return 0

            # Exit on opposite crossover
            if pos.direction == 1 and fast_ema < slow_ema:
                engine.close_position_signal(bar_idx, 'EMA_CROSSOVER')
                self.trailing_stop_price = None
            elif pos.direction == -1 and fast_ema > slow_ema:
                engine.close_position_signal(bar_idx, 'EMA_CROSSOVER')
                self.trailing_stop_price = None

            return 0

        # Entry conditions - need ADX above threshold
        if adx < self.params['adx_threshold']:
            return 0

        # Bullish crossover
        if fast_ema > slow_ema and prev_fast <= prev_slow:
            # Initialize trailing stop
            self.trailing_stop_price = close - atr * self.params['trailing_atr_mult']
            logger.debug(f"LONG signal: EMA cross, ADX={adx:.1f}")
            return 1

        # Bearish crossover
        if fast_ema < slow_ema and prev_fast >= prev_slow:
            # Initialize trailing stop
            self.trailing_stop_price = close + atr * self.params['trailing_atr_mult']
            logger.debug(f"SHORT signal: EMA cross, ADX={adx:.1f}")
            return -1

        return 0

    def _calculate_signal_manual(self, engine: Any, bar_idx: int) -> int:
        """Calculate signal manually."""
        from ..data.indicators import TechnicalIndicators

        # Get price history
        n = self.params['slow_ema'] + 20
        start_idx = max(0, bar_idx - n)

        close_series = pd.Series([
            engine.get_feature(i, 'close') for i in range(start_idx, bar_idx + 1)
        ])
        high_series = pd.Series([
            engine.get_feature(i, 'high') for i in range(start_idx, bar_idx + 1)
        ])
        low_series = pd.Series([
            engine.get_feature(i, 'low') for i in range(start_idx, bar_idx + 1)
        ])

        if len(close_series) < n:
            return 0

        # Calculate indicators
        fast_ema = TechnicalIndicators.ema(close_series, self.params['fast_ema'])
        slow_ema = TechnicalIndicators.ema(close_series, self.params['slow_ema'])
        adx, _, _ = TechnicalIndicators.adx(
            high_series, low_series, close_series, self.params['adx_period']
        )

        # Check conditions
        if adx.iloc[-1] < self.params['adx_threshold']:
            return 0

        # Crossover
        if fast_ema.iloc[-1] > slow_ema.iloc[-1] and fast_ema.iloc[-2] <= slow_ema.iloc[-2]:
            return 1
        if fast_ema.iloc[-1] < slow_ema.iloc[-1] and fast_ema.iloc[-2] >= slow_ema.iloc[-2]:
            return -1

        return 0

    def calculate_stop_loss(
        self,
        entry_price: float,
        direction: int,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """Calculate initial stop loss."""
        try:
            atr = engine.get_feature(bar_idx, 'atr')
        except (KeyError, AttributeError):
            atr = entry_price * 0.01

        stop_distance = atr * self.params['initial_sl_atr_mult']

        if direction == 1:
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance


class BreakoutStrategy(BaseStrategy):
    """
    Breakout Strategy using Donchian Channels.

    Entry on price breaking above/below N-period high/low.
    """

    def __init__(
        self,
        breakout_period: int = 20,
        exit_period: int = 10,
        atr_period: int = 14,
        atr_filter_mult: float = 1.5
    ):
        """
        Initialize Breakout Strategy.

        Args:
            breakout_period: Period for breakout detection
            exit_period: Period for exit channel
            atr_period: ATR period
            atr_filter_mult: ATR multiplier for volatility filter
        """
        super().__init__(
            name="Breakout",
            breakout_period=breakout_period,
            exit_period=exit_period,
            atr_period=atr_period,
            atr_filter_mult=atr_filter_mult
        )

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal."""
        if bar_idx < self.params['breakout_period'] + 5:
            return 0

        # Get current values
        close = engine.get_feature(bar_idx, 'close')
        high = engine.get_feature(bar_idx, 'high')
        low = engine.get_feature(bar_idx, 'low')

        # Calculate channel
        highs = [engine.get_feature(i, 'high')
                 for i in range(bar_idx - self.params['breakout_period'], bar_idx)]
        lows = [engine.get_feature(i, 'low')
                for i in range(bar_idx - self.params['breakout_period'], bar_idx)]

        channel_high = max(highs)
        channel_low = min(lows)

        # Check for position
        if engine.has_position():
            pos = engine.get_current_position()

            # Exit on shorter period channel
            exit_highs = highs[-self.params['exit_period']:]
            exit_lows = lows[-self.params['exit_period']:]

            exit_high = max(exit_highs)
            exit_low = min(exit_lows)

            if pos.direction == 1 and low < exit_low:
                engine.close_position_signal(bar_idx, 'CHANNEL_EXIT')
            elif pos.direction == -1 and high > exit_high:
                engine.close_position_signal(bar_idx, 'CHANNEL_EXIT')

            return 0

        # Entry signals
        if high > channel_high:
            return 1
        if low < channel_low:
            return -1

        return 0
