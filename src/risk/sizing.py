"""
Position Sizing Module
======================

Various position sizing methods for risk management.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class PositionSizer:
    """
    Position sizing calculator with multiple methods.

    Methods:
    - Fixed fractional
    - Kelly criterion
    - Volatility-adjusted
    - ATR-based
    - Optimal F
    """

    def __init__(
        self,
        method: str = "fixed_fractional",
        base_risk_pct: float = 0.01,
        min_size: float = 0.01,
        max_size: float = 10.0
    ):
        """
        Initialize Position Sizer.

        Args:
            method: Sizing method to use
            base_risk_pct: Base risk percentage
            min_size: Minimum position size (lots)
            max_size: Maximum position size (lots)
        """
        self.method = method
        self.base_risk_pct = base_risk_pct
        self.min_size = min_size
        self.max_size = max_size

        # For Kelly calculation
        self.trade_history: list = []

    def calculate_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float = 0.0001,
        **kwargs
    ) -> float:
        """
        Calculate position size.

        Args:
            capital: Available capital
            entry_price: Entry price
            stop_loss_price: Stop loss price
            pip_value: Value of one pip
            **kwargs: Additional arguments for specific methods

        Returns:
            Position size in lots
        """
        if self.method == "fixed_fractional":
            size = self._fixed_fractional(capital, entry_price, stop_loss_price, pip_value)
        elif self.method == "kelly_criterion":
            size = self._kelly_criterion(capital, entry_price, stop_loss_price, pip_value)
        elif self.method == "volatility_adjusted":
            size = self._volatility_adjusted(
                capital, entry_price, stop_loss_price, pip_value,
                current_volatility=kwargs.get('volatility', 0.01),
                target_volatility=kwargs.get('target_volatility', 0.01)
            )
        elif self.method == "atr_based":
            size = self._atr_based(
                capital, entry_price,
                atr=kwargs.get('atr', entry_price * 0.01),
                atr_multiplier=kwargs.get('atr_multiplier', 2.0)
            )
        elif self.method == "fixed_lots":
            size = kwargs.get('fixed_lots', 0.01)
        else:
            raise ValueError(f"Unknown sizing method: {self.method}")

        # Apply bounds
        size = max(self.min_size, min(size, self.max_size))

        return round(size, 2)

    def _fixed_fractional(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float
    ) -> float:
        """
        Fixed fractional position sizing.

        Risk a fixed percentage of capital on each trade.
        """
        risk_amount = capital * self.base_risk_pct
        stop_distance = abs(entry_price - stop_loss_price)

        # Convert to pips
        stop_pips = stop_distance / pip_value

        # Risk per pip for one standard lot (100,000 units)
        risk_per_lot = stop_pips * 10  # $10 per pip for standard lot

        if risk_per_lot <= 0:
            return self.min_size

        size = risk_amount / risk_per_lot

        return size

    def _kelly_criterion(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float
    ) -> float:
        """
        Kelly criterion position sizing.

        Requires trade history to calculate win rate and avg win/loss.
        """
        if len(self.trade_history) < 10:
            # Not enough history, use conservative fixed fractional
            return self._fixed_fractional(capital, entry_price, stop_loss_price, pip_value) * 0.5

        # Calculate statistics from history
        wins = [t['pnl'] for t in self.trade_history if t['pnl'] > 0]
        losses = [abs(t['pnl']) for t in self.trade_history if t['pnl'] < 0]

        if not wins or not losses:
            return self._fixed_fractional(capital, entry_price, stop_loss_price, pip_value) * 0.5

        win_rate = len(wins) / len(self.trade_history)
        avg_win = np.mean(wins)
        avg_loss = np.mean(losses)

        # Kelly formula
        b = avg_win / avg_loss
        p = win_rate
        q = 1 - p

        kelly = (p * b - q) / b

        # Use half Kelly for safety
        kelly = max(0, kelly * 0.5)
        kelly = min(kelly, 0.25)  # Cap at 25%

        # Convert to lots
        risk_amount = capital * kelly
        return self._convert_risk_to_lots(risk_amount, entry_price, stop_loss_price, pip_value)

    def _volatility_adjusted(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float,
        current_volatility: float,
        target_volatility: float
    ) -> float:
        """
        Volatility-adjusted position sizing.

        Reduces size in high volatility, increases in low volatility.
        """
        if current_volatility <= 0:
            return self._fixed_fractional(capital, entry_price, stop_loss_price, pip_value)

        # Adjust risk based on volatility ratio
        vol_ratio = target_volatility / current_volatility
        vol_ratio = max(0.5, min(vol_ratio, 2.0))  # Bound adjustment

        adjusted_risk = self.base_risk_pct * vol_ratio
        risk_amount = capital * adjusted_risk

        return self._convert_risk_to_lots(risk_amount, entry_price, stop_loss_price, pip_value)

    def _atr_based(
        self,
        capital: float,
        entry_price: float,
        atr: float,
        atr_multiplier: float
    ) -> float:
        """
        ATR-based position sizing.

        Uses ATR for dynamic stop loss distance.
        """
        risk_amount = capital * self.base_risk_pct
        stop_distance = atr * atr_multiplier

        # Calculate size
        if stop_distance <= 0:
            return self.min_size

        # Position value that results in risk_amount loss at stop
        position_value = risk_amount / (stop_distance / entry_price)

        # Convert to lots (standard lot = 100,000)
        size = position_value / 100000

        return size

    def _convert_risk_to_lots(
        self,
        risk_amount: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float
    ) -> float:
        """Convert risk amount to lot size."""
        stop_distance = abs(entry_price - stop_loss_price)
        stop_pips = stop_distance / pip_value
        risk_per_lot = stop_pips * 10

        if risk_per_lot <= 0:
            return self.min_size

        return risk_amount / risk_per_lot

    def add_trade(self, pnl: float) -> None:
        """Add trade result for Kelly calculation."""
        self.trade_history.append({'pnl': pnl})

        # Keep only recent trades
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]

    def get_statistics(self) -> Dict:
        """Get sizing statistics."""
        if not self.trade_history:
            return {}

        pnls = [t['pnl'] for t in self.trade_history]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        return {
            'total_trades': len(self.trade_history),
            'win_rate': len(wins) / len(pnls) if pnls else 0,
            'avg_win': np.mean(wins) if wins else 0,
            'avg_loss': np.mean([abs(l) for l in losses]) if losses else 0,
            'expectancy': np.mean(pnls) if pnls else 0
        }


class DynamicSizer:
    """
    Dynamic position sizer that adapts to market conditions.

    Considers:
    - Recent performance
    - Market volatility regime
    - Drawdown state
    - Correlation with existing positions
    """

    def __init__(
        self,
        base_sizer: PositionSizer,
        drawdown_reduction: bool = True,
        streak_adjustment: bool = True
    ):
        """
        Initialize Dynamic Sizer.

        Args:
            base_sizer: Base position sizer
            drawdown_reduction: Reduce size during drawdowns
            streak_adjustment: Adjust for winning/losing streaks
        """
        self.base_sizer = base_sizer
        self.drawdown_reduction = drawdown_reduction
        self.streak_adjustment = streak_adjustment

        # Tracking
        self.peak_capital = 0
        self.consecutive_wins = 0
        self.consecutive_losses = 0

    def calculate_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        pip_value: float = 0.0001,
        **kwargs
    ) -> float:
        """Calculate dynamically adjusted position size."""
        # Get base size
        base_size = self.base_sizer.calculate_size(
            capital, entry_price, stop_loss_price, pip_value, **kwargs
        )

        adjustment = 1.0

        # Drawdown adjustment
        if self.drawdown_reduction and self.peak_capital > 0:
            drawdown = (self.peak_capital - capital) / self.peak_capital

            if drawdown > 0.1:  # 10% drawdown
                adjustment *= 0.75
            if drawdown > 0.15:  # 15% drawdown
                adjustment *= 0.5
            if drawdown > 0.2:  # 20% drawdown
                adjustment *= 0.25

        # Streak adjustment
        if self.streak_adjustment:
            # Reduce size after losing streak
            if self.consecutive_losses >= 3:
                adjustment *= 0.75
            if self.consecutive_losses >= 5:
                adjustment *= 0.5

            # Slight increase after winning streak (but capped)
            if self.consecutive_wins >= 3:
                adjustment *= 1.1
            if self.consecutive_wins >= 5:
                adjustment *= 1.2

        # Apply adjustment
        adjusted_size = base_size * adjustment

        # Ensure within bounds
        adjusted_size = max(self.base_sizer.min_size, min(adjusted_size, self.base_sizer.max_size))

        return round(adjusted_size, 2)

    def update(self, capital: float, trade_pnl: float) -> None:
        """Update state after trade."""
        # Update peak
        if capital > self.peak_capital:
            self.peak_capital = capital

        # Update streaks
        if trade_pnl > 0:
            self.consecutive_wins += 1
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1
            self.consecutive_wins = 0

        # Update base sizer
        self.base_sizer.add_trade(trade_pnl)
