"""
Base Strategy Module
====================

Abstract base class for all trading strategies.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.

    All strategies must implement:
    - get_signal(): Returns trading signal (1=buy, -1=sell, 0=hold)

    Optional methods:
    - calculate_stop_loss(): Dynamic stop loss calculation
    - calculate_take_profit(): Dynamic take profit calculation
    - fit(): For ML strategies that need training
    """

    def __init__(self, name: str = "BaseStrategy", **params):
        """
        Initialize strategy.

        Args:
            name: Strategy name
            **params: Strategy parameters
        """
        self.name = name
        self.params = params
        self.is_fitted = False

        logger.info(f"Initialized strategy: {self.name}")

    @abstractmethod
    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """
        Generate trading signal for current bar.

        Args:
            engine: Backtest engine instance
            bar_idx: Current bar index

        Returns:
            Signal: 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        pass

    def calculate_stop_loss(
        self,
        entry_price: float,
        direction: int,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """
        Calculate stop loss price.

        Args:
            entry_price: Entry price
            direction: Trade direction (1=long, -1=short)
            engine: Backtest engine
            bar_idx: Current bar index

        Returns:
            Stop loss price or None
        """
        return None

    def calculate_take_profit(
        self,
        entry_price: float,
        direction: int,
        stop_loss: float,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """
        Calculate take profit price.

        Args:
            entry_price: Entry price
            direction: Trade direction (1=long, -1=short)
            stop_loss: Stop loss price
            engine: Backtest engine
            bar_idx: Current bar index

        Returns:
            Take profit price or None
        """
        return None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> "BaseStrategy":
        """
        Train the strategy (for ML-based strategies).

        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Self for method chaining
        """
        self.is_fitted = True
        return self

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Get feature importance (for ML strategies).

        Returns:
            DataFrame with feature names and importance scores
        """
        return None

    def get_params(self) -> Dict[str, Any]:
        """
        Get strategy parameters.

        Returns:
            Dictionary of parameters
        """
        return self.params.copy()

    def set_params(self, **params) -> "BaseStrategy":
        """
        Set strategy parameters.

        Args:
            **params: Parameters to set

        Returns:
            Self for method chaining
        """
        self.params.update(params)
        return self

    def __repr__(self) -> str:
        return f"{self.name}({self.params})"


class SignalFilter:
    """
    Signal filtering utilities for strategy enhancement.

    Filters signals based on:
    - Volatility regime
    - Trend direction
    - Time of day
    - Correlation with other signals
    """

    @staticmethod
    def volatility_filter(
        signal: int,
        volatility: float,
        low_vol_threshold: float = 0.1,
        high_vol_threshold: float = 0.3
    ) -> int:
        """
        Filter signal based on volatility.

        Args:
            signal: Original signal
            volatility: Current volatility measure
            low_vol_threshold: Suppress signals below this
            high_vol_threshold: Suppress signals above this

        Returns:
            Filtered signal
        """
        if volatility < low_vol_threshold or volatility > high_vol_threshold:
            return 0
        return signal

    @staticmethod
    def trend_filter(
        signal: int,
        trend: int,
        only_with_trend: bool = True
    ) -> int:
        """
        Filter signal based on trend direction.

        Args:
            signal: Original signal
            trend: Trend direction (1=up, -1=down, 0=ranging)
            only_with_trend: If True, only allow signals in trend direction

        Returns:
            Filtered signal
        """
        if only_with_trend:
            if signal == 1 and trend <= 0:
                return 0
            if signal == -1 and trend >= 0:
                return 0
        return signal

    @staticmethod
    def time_filter(
        signal: int,
        hour: int,
        allowed_hours: List[int] = None
    ) -> int:
        """
        Filter signal based on time of day.

        Args:
            signal: Original signal
            hour: Current hour (0-23)
            allowed_hours: List of hours when trading is allowed

        Returns:
            Filtered signal
        """
        if allowed_hours is None:
            # Default: trade during main sessions (8-20 UTC)
            allowed_hours = list(range(8, 21))

        if hour not in allowed_hours:
            return 0
        return signal

    @staticmethod
    def confirmation_filter(
        primary_signal: int,
        confirmation_signals: List[int],
        min_confirmations: int = 1
    ) -> int:
        """
        Filter signal based on confirmation from other signals.

        Args:
            primary_signal: Main signal
            confirmation_signals: List of confirming signals
            min_confirmations: Minimum confirmations required

        Returns:
            Filtered signal
        """
        if primary_signal == 0:
            return 0

        confirmations = sum(1 for s in confirmation_signals if s == primary_signal)

        if confirmations >= min_confirmations:
            return primary_signal
        return 0


class PositionSizer:
    """
    Position sizing utilities.

    Implements various position sizing methods:
    - Fixed fractional
    - Kelly criterion
    - Volatility-based
    """

    @staticmethod
    def fixed_fractional(
        capital: float,
        risk_pct: float,
        stop_loss_pips: float,
        pip_value: float = 0.0001,
        price: float = 1.0
    ) -> float:
        """
        Calculate position size using fixed fractional method.

        Args:
            capital: Available capital
            risk_pct: Risk per trade as decimal (e.g., 0.01 for 1%)
            stop_loss_pips: Stop loss distance in pips
            pip_value: Value of one pip
            price: Current price

        Returns:
            Position size (lots)
        """
        risk_amount = capital * risk_pct
        risk_per_lot = stop_loss_pips * pip_value * 100000  # Standard lot
        size = risk_amount / risk_per_lot

        return max(0.01, round(size, 2))  # Minimum 0.01 lots

    @staticmethod
    def kelly_criterion(
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        kelly_fraction: float = 0.5
    ) -> float:
        """
        Calculate Kelly criterion for optimal bet size.

        Args:
            win_rate: Historical win rate (0-1)
            avg_win: Average winning trade
            avg_loss: Average losing trade (positive number)
            kelly_fraction: Fraction of Kelly to use (default 0.5 = half Kelly)

        Returns:
            Optimal bet fraction (0-1)
        """
        if avg_loss <= 0 or win_rate <= 0:
            return 0

        b = avg_win / avg_loss  # Win/loss ratio
        p = win_rate
        q = 1 - p

        kelly = (p * b - q) / b

        # Apply fraction and bound
        kelly = max(0, kelly * kelly_fraction)
        kelly = min(kelly, 0.25)  # Cap at 25% of capital

        return kelly

    @staticmethod
    def volatility_adjusted(
        capital: float,
        base_risk_pct: float,
        current_volatility: float,
        target_volatility: float,
        min_size: float = 0.01,
        max_size: float = 1.0
    ) -> float:
        """
        Adjust position size based on volatility.

        Args:
            capital: Available capital
            base_risk_pct: Base risk percentage
            current_volatility: Current volatility measure
            target_volatility: Target volatility for sizing
            min_size: Minimum position size
            max_size: Maximum position size

        Returns:
            Adjusted position size
        """
        if current_volatility <= 0:
            return min_size

        vol_ratio = target_volatility / current_volatility
        adjusted_risk = base_risk_pct * vol_ratio
        adjusted_risk = max(0.001, min(adjusted_risk, 0.05))  # Bound risk

        size = capital * adjusted_risk / 1000  # Approximate lot sizing

        return max(min_size, min(size, max_size))
