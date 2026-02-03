"""
Risk Manager Module
===================

Central risk management for trading operations.
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from ..utils.config import get_config


@dataclass
class RiskLimits:
    """Risk limit configuration."""
    max_risk_per_trade: float = 0.01      # 1% of capital
    max_daily_loss: float = 0.03          # 3% daily stop
    max_positions: int = 2                 # Maximum concurrent positions
    max_correlation: float = 0.7           # Max correlation between positions
    max_sector_exposure: float = 0.5       # Max exposure to single sector
    max_leverage: float = 10.0             # Maximum leverage
    min_account_balance: float = 100.0     # Minimum balance to trade


@dataclass
class TradeValidation:
    """Result of trade validation."""
    is_valid: bool
    rejection_reason: Optional[str] = None
    position_size: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk_amount: float = 0.0
    risk_reward_ratio: float = 0.0


class RiskManager:
    """
    Central risk management class.

    Handles:
    - Position sizing
    - Daily loss tracking
    - Trade validation
    - Risk limit enforcement
    """

    def __init__(
        self,
        initial_capital: float,
        limits: Optional[RiskLimits] = None
    ):
        """
        Initialize Risk Manager.

        Args:
            initial_capital: Starting capital
            limits: Risk limit configuration
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.limits = limits or self._load_limits_from_config()

        # Tracking
        self.daily_pnl: Dict[date, float] = {}
        self.open_positions: List[Dict] = []
        self.trade_history: List[Dict] = []

        # Today's tracking
        self._today = date.today()
        self._today_pnl = 0.0
        self._is_trading_blocked = False
        self._block_reason = ""

        logger.info(f"RiskManager initialized - Capital: ${initial_capital:,.2f}")

    def _load_limits_from_config(self) -> RiskLimits:
        """Load risk limits from configuration."""
        return RiskLimits(
            max_risk_per_trade=get_config('risk.max_risk_per_trade', 0.01),
            max_daily_loss=get_config('risk.max_daily_loss', 0.03),
            max_positions=get_config('risk.max_positions', 2),
            max_correlation=get_config('risk.max_correlation', 0.7),
        )

    def validate_trade(
        self,
        signal: int,
        symbol: str,
        entry_price: float,
        stop_loss_price: float,
        take_profit_price: Optional[float] = None,
        atr: Optional[float] = None
    ) -> TradeValidation:
        """
        Validate a potential trade against risk limits.

        Args:
            signal: Trade direction (1=long, -1=short)
            symbol: Trading symbol
            entry_price: Proposed entry price
            stop_loss_price: Proposed stop loss price
            take_profit_price: Proposed take profit price
            atr: Current ATR for volatility-based sizing

        Returns:
            TradeValidation result
        """
        # Check if trading is blocked
        if self._is_trading_blocked:
            return TradeValidation(
                is_valid=False,
                rejection_reason=f"Trading blocked: {self._block_reason}"
            )

        # Check daily loss limit
        if self._check_daily_loss_exceeded():
            self._block_trading("Daily loss limit exceeded")
            return TradeValidation(
                is_valid=False,
                rejection_reason="Daily loss limit exceeded"
            )

        # Check maximum positions
        if len(self.open_positions) >= self.limits.max_positions:
            return TradeValidation(
                is_valid=False,
                rejection_reason=f"Maximum positions ({self.limits.max_positions}) reached"
            )

        # Check minimum balance
        if self.current_capital < self.limits.min_account_balance:
            return TradeValidation(
                is_valid=False,
                rejection_reason=f"Account balance below minimum (${self.limits.min_account_balance})"
            )

        # Calculate stop loss distance
        stop_distance = abs(entry_price - stop_loss_price)
        stop_pct = stop_distance / entry_price

        # Calculate position size based on risk
        risk_amount = self.current_capital * self.limits.max_risk_per_trade
        position_size = self._calculate_position_size(
            risk_amount, stop_distance, entry_price
        )

        # Check leverage
        position_value = position_size * entry_price
        leverage = position_value / self.current_capital

        if leverage > self.limits.max_leverage:
            position_size = (self.limits.max_leverage * self.current_capital) / entry_price
            logger.warning(f"Position size reduced due to leverage limit")

        # Calculate risk-reward ratio
        if take_profit_price is not None:
            tp_distance = abs(take_profit_price - entry_price)
            risk_reward = tp_distance / stop_distance if stop_distance > 0 else 0
        else:
            risk_reward = 0
            take_profit_price = entry_price  # Will be updated later

        return TradeValidation(
            is_valid=True,
            position_size=position_size,
            stop_loss=stop_loss_price,
            take_profit=take_profit_price,
            risk_amount=risk_amount,
            risk_reward_ratio=risk_reward
        )

    def _calculate_position_size(
        self,
        risk_amount: float,
        stop_distance: float,
        entry_price: float
    ) -> float:
        """
        Calculate position size based on risk.

        Args:
            risk_amount: Amount willing to risk
            stop_distance: Distance to stop loss in price units
            entry_price: Entry price

        Returns:
            Position size in lots
        """
        if stop_distance <= 0:
            return 0.01  # Minimum size

        # For forex pairs (assuming standard lot = 100,000 units)
        pip_value = 0.0001
        standard_lot_value = 100000

        # Risk per lot
        risk_per_lot = (stop_distance / pip_value) * 10  # $10 per pip for standard lot

        # Calculate lots
        lots = risk_amount / risk_per_lot if risk_per_lot > 0 else 0.01

        # Round to 2 decimal places and enforce minimum
        lots = max(0.01, round(lots, 2))

        return lots

    def update_capital(self, new_capital: float) -> None:
        """Update current capital."""
        self.current_capital = new_capital

    def record_trade_result(
        self,
        symbol: str,
        pnl: float,
        entry_time: datetime,
        exit_time: datetime
    ) -> None:
        """
        Record a completed trade.

        Args:
            symbol: Trading symbol
            pnl: Profit/loss from trade
            entry_time: Trade entry time
            exit_time: Trade exit time
        """
        # Update capital
        self.current_capital += pnl

        # Update daily PnL
        trade_date = exit_time.date()
        if trade_date not in self.daily_pnl:
            self.daily_pnl[trade_date] = 0.0
        self.daily_pnl[trade_date] += pnl

        # Update today's tracking
        if trade_date == date.today():
            self._today_pnl += pnl

        # Record trade
        self.trade_history.append({
            'symbol': symbol,
            'pnl': pnl,
            'entry_time': entry_time,
            'exit_time': exit_time,
            'date': trade_date
        })

        logger.info(f"Trade recorded: {symbol} PnL=${pnl:.2f}, Daily PnL=${self._today_pnl:.2f}")

        # Check daily loss limit
        if self._check_daily_loss_exceeded():
            self._block_trading("Daily loss limit exceeded after trade")

    def add_position(self, position: Dict) -> None:
        """Add an open position to tracking."""
        self.open_positions.append(position)

    def remove_position(self, symbol: str) -> None:
        """Remove a closed position from tracking."""
        self.open_positions = [p for p in self.open_positions if p.get('symbol') != symbol]

    def _check_daily_loss_exceeded(self) -> bool:
        """Check if daily loss limit has been exceeded."""
        today = date.today()

        # Reset if new day
        if today != self._today:
            self._today = today
            self._today_pnl = 0.0
            self._is_trading_blocked = False
            self._block_reason = ""

        daily_loss_limit = self.current_capital * self.limits.max_daily_loss

        return self._today_pnl < -daily_loss_limit

    def _block_trading(self, reason: str) -> None:
        """Block trading for the rest of the day."""
        self._is_trading_blocked = True
        self._block_reason = reason
        logger.warning(f"Trading blocked: {reason}")

    def is_trading_allowed(self) -> Tuple[bool, str]:
        """
        Check if trading is currently allowed.

        Returns:
            Tuple of (is_allowed, reason_if_not)
        """
        if self._is_trading_blocked:
            return False, self._block_reason

        if self.current_capital < self.limits.min_account_balance:
            return False, "Insufficient capital"

        return True, ""

    def calculate_kelly_size(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        kelly_fraction: float = 0.5
    ) -> float:
        """
        Calculate position size using Kelly Criterion.

        Args:
            win_rate: Historical win rate (0-1)
            avg_win: Average winning trade amount
            avg_loss: Average losing trade amount
            kelly_fraction: Fraction of Kelly to use (default 0.5 = half Kelly)

        Returns:
            Optimal bet fraction (0-1)
        """
        if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
            return 0

        b = avg_win / avg_loss  # Win/loss ratio
        p = win_rate
        q = 1 - p

        # Kelly formula
        kelly = (p * b - q) / b

        # Apply fraction and bounds
        kelly = max(0, kelly * kelly_fraction)
        kelly = min(kelly, 0.25)  # Cap at 25%

        return kelly

    def get_risk_metrics(self) -> Dict[str, Any]:
        """
        Get current risk metrics summary.

        Returns:
            Dictionary of risk metrics
        """
        # Calculate drawdown
        peak_capital = max(self.initial_capital, self.current_capital)
        drawdown = (peak_capital - self.current_capital) / peak_capital

        # Recent performance
        recent_trades = self.trade_history[-30:] if self.trade_history else []
        if recent_trades:
            recent_wins = [t for t in recent_trades if t['pnl'] > 0]
            win_rate = len(recent_wins) / len(recent_trades)
            avg_pnl = sum(t['pnl'] for t in recent_trades) / len(recent_trades)
        else:
            win_rate = 0
            avg_pnl = 0

        return {
            'current_capital': self.current_capital,
            'initial_capital': self.initial_capital,
            'total_return_pct': (self.current_capital / self.initial_capital - 1) * 100,
            'current_drawdown_pct': drawdown * 100,
            'open_positions': len(self.open_positions),
            'max_positions': self.limits.max_positions,
            'today_pnl': self._today_pnl,
            'daily_loss_limit': self.current_capital * self.limits.max_daily_loss,
            'is_trading_allowed': not self._is_trading_blocked,
            'recent_win_rate': win_rate,
            'recent_avg_pnl': avg_pnl,
            'total_trades': len(self.trade_history)
        }

    def calculate_var(
        self,
        returns: pd.Series,
        confidence_level: float = 0.95,
        holding_period: int = 1
    ) -> float:
        """
        Calculate Value at Risk.

        Args:
            returns: Historical returns series
            confidence_level: Confidence level (default 95%)
            holding_period: Holding period in days

        Returns:
            VaR as percentage of portfolio
        """
        # Historical VaR
        var_percentile = (1 - confidence_level) * 100
        var = np.percentile(returns, var_percentile)

        # Scale by holding period
        var = var * np.sqrt(holding_period)

        return abs(var) * self.current_capital

    def calculate_expected_shortfall(
        self,
        returns: pd.Series,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Expected Shortfall (CVaR).

        Args:
            returns: Historical returns series
            confidence_level: Confidence level

        Returns:
            Expected shortfall as percentage
        """
        var_percentile = (1 - confidence_level) * 100
        var = np.percentile(returns, var_percentile)

        # Average of returns below VaR
        es = returns[returns <= var].mean()

        return abs(es) * self.current_capital
