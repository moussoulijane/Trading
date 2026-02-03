"""
Backtesting Engine
==================

Production-grade backtesting engine with realistic execution simulation.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from loguru import logger

from ..utils.config import get_config


@dataclass
class Trade:
    """Represents a completed trade."""
    entry_time: datetime
    exit_time: datetime
    direction: int  # 1 for long, -1 for short
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pct: float
    commission: float
    slippage: float
    exit_reason: str
    holding_bars: int
    max_favorable_excursion: float = 0.0
    max_adverse_excursion: float = 0.0


@dataclass
class Position:
    """Represents an open position."""
    entry_time: datetime
    direction: int
    entry_price: float
    size: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    trailing_stop: bool = False
    trailing_stop_distance: float = 0.0


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 10000.0
    commission_pct: float = 0.0
    spread_pips: float = 0.8
    pip_value: float = 0.0001
    slippage_pips: float = 0.5
    use_monte_carlo_slippage: bool = True
    max_positions: int = 1
    margin_requirement: float = 0.01  # 1% margin for 100:1 leverage
    risk_free_rate: float = 0.02  # For Sharpe calculation


class BacktestEngine:
    """
    Sophisticated backtesting engine with realistic execution simulation.

    Features:
    - Realistic spread and slippage modeling
    - Position sizing with margin requirements
    - Stop loss and take profit orders
    - Trailing stops
    - Multiple position support
    - Detailed trade logging
    - Real-time equity tracking
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        """
        Initialize backtesting engine.

        Args:
            config: Backtesting configuration
        """
        self.config = config or BacktestConfig()

        # State
        self.capital = self.config.initial_capital
        self.equity = self.config.initial_capital
        self.positions: List[Position] = []
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.current_bar: int = 0
        self.data: Optional[pd.DataFrame] = None

        # Statistics
        self.peak_equity = self.config.initial_capital
        self.max_drawdown = 0.0
        self.total_commission = 0.0
        self.total_slippage = 0.0

        logger.info(f"BacktestEngine initialized - Capital: ${self.config.initial_capital:,.2f}")

    def reset(self) -> None:
        """Reset engine state for new backtest."""
        self.capital = self.config.initial_capital
        self.equity = self.config.initial_capital
        self.positions = []
        self.trades = []
        self.equity_curve = []
        self.current_bar = 0
        self.peak_equity = self.config.initial_capital
        self.max_drawdown = 0.0
        self.total_commission = 0.0
        self.total_slippage = 0.0

    def run(
        self,
        data: pd.DataFrame,
        strategy: Callable,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        Run backtest with given strategy.

        Args:
            data: OHLCV DataFrame with features
            strategy: Strategy function that takes (engine, bar_index) and returns signal
            progress_callback: Optional callback for progress updates

        Returns:
            Dictionary with backtest results
        """
        self.reset()
        self.data = data

        n_bars = len(data)
        logger.info(f"Starting backtest: {n_bars} bars")

        for i in range(n_bars):
            self.current_bar = i
            current_time = data.index[i]
            current_price = data['close'].iloc[i]

            # Update equity
            self._update_equity(current_price)

            # Check stop loss / take profit
            self._check_exit_orders(i)

            # Get signal from strategy
            signal = strategy(self, i)

            # Execute signal
            if signal != 0 and len(self.positions) < self.config.max_positions:
                self._execute_signal(signal, i)

            # Record equity
            self.equity_curve.append((current_time, self.equity))

            # Progress callback
            if progress_callback and i % 1000 == 0:
                progress_callback(i / n_bars)

        # Close any remaining positions
        self._close_all_positions(len(data) - 1, 'END_OF_DATA')

        # Calculate final metrics
        results = self._calculate_results()

        logger.info(f"Backtest complete - Final Equity: ${self.equity:,.2f}, "
                   f"Return: {results['total_return_pct']:.2f}%")

        return results

    def _execute_signal(self, signal: int, bar_idx: int) -> None:
        """
        Execute a trading signal.

        Args:
            signal: 1 for buy, -1 for sell
            bar_idx: Current bar index
        """
        current_price = self.data['close'].iloc[bar_idx]
        current_time = self.data.index[bar_idx]

        # Calculate execution price with spread and slippage
        spread_cost = self.config.spread_pips * self.config.pip_value
        slippage = self._calculate_slippage()

        if signal == 1:  # Buy
            exec_price = current_price + (spread_cost / 2) + slippage
        else:  # Sell
            exec_price = current_price - (spread_cost / 2) - slippage

        # Calculate position size based on available capital
        position_value = self.capital * 0.95  # Use 95% of capital
        size = position_value / exec_price

        # Commission
        commission = position_value * self.config.commission_pct

        # Create position
        position = Position(
            entry_time=current_time,
            direction=signal,
            entry_price=exec_price,
            size=size
        )

        self.positions.append(position)
        self.capital -= commission
        self.total_commission += commission
        self.total_slippage += slippage * size

        logger.debug(f"Opened {'LONG' if signal == 1 else 'SHORT'} @ {exec_price:.5f}, "
                    f"Size: {size:.2f}")

    def _calculate_slippage(self) -> float:
        """Calculate realistic slippage."""
        if self.config.use_monte_carlo_slippage:
            # Random slippage from exponential distribution
            base_slippage = self.config.slippage_pips * self.config.pip_value
            return np.random.exponential(base_slippage)
        else:
            return self.config.slippage_pips * self.config.pip_value

    def _update_equity(self, current_price: float) -> None:
        """Update equity based on open positions."""
        unrealized_pnl = 0.0

        for pos in self.positions:
            if pos.direction == 1:  # Long
                unrealized_pnl += (current_price - pos.entry_price) * pos.size
            else:  # Short
                unrealized_pnl += (pos.entry_price - current_price) * pos.size

        self.equity = self.capital + unrealized_pnl

        # Track drawdown
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        else:
            drawdown = (self.peak_equity - self.equity) / self.peak_equity
            if drawdown > self.max_drawdown:
                self.max_drawdown = drawdown

    def _check_exit_orders(self, bar_idx: int) -> None:
        """Check and execute stop loss / take profit orders."""
        if not self.positions:
            return

        high = self.data['high'].iloc[bar_idx]
        low = self.data['low'].iloc[bar_idx]

        positions_to_close = []

        for i, pos in enumerate(self.positions):
            exit_reason = None
            exit_price = None

            if pos.stop_loss is not None:
                if pos.direction == 1 and low <= pos.stop_loss:
                    exit_reason = 'STOP_LOSS'
                    exit_price = pos.stop_loss
                elif pos.direction == -1 and high >= pos.stop_loss:
                    exit_reason = 'STOP_LOSS'
                    exit_price = pos.stop_loss

            if pos.take_profit is not None and exit_reason is None:
                if pos.direction == 1 and high >= pos.take_profit:
                    exit_reason = 'TAKE_PROFIT'
                    exit_price = pos.take_profit
                elif pos.direction == -1 and low <= pos.take_profit:
                    exit_reason = 'TAKE_PROFIT'
                    exit_price = pos.take_profit

            if exit_reason:
                positions_to_close.append((i, exit_price, exit_reason))

        # Close positions (in reverse order to maintain indices)
        for i, exit_price, exit_reason in reversed(positions_to_close):
            self._close_position(i, bar_idx, exit_reason, exit_price)

    def _close_position(
        self,
        position_idx: int,
        bar_idx: int,
        reason: str,
        exit_price: Optional[float] = None
    ) -> None:
        """
        Close a position.

        Args:
            position_idx: Index of position to close
            bar_idx: Current bar index
            reason: Exit reason
            exit_price: Optional specific exit price
        """
        pos = self.positions[position_idx]
        current_time = self.data.index[bar_idx]

        if exit_price is None:
            current_price = self.data['close'].iloc[bar_idx]
            spread_cost = self.config.spread_pips * self.config.pip_value
            slippage = self._calculate_slippage()

            if pos.direction == 1:  # Closing long
                exit_price = current_price - (spread_cost / 2) - slippage
            else:  # Closing short
                exit_price = current_price + (spread_cost / 2) + slippage

        # Calculate PnL
        if pos.direction == 1:
            pnl = (exit_price - pos.entry_price) * pos.size
        else:
            pnl = (pos.entry_price - exit_price) * pos.size

        pnl_pct = pnl / (pos.entry_price * pos.size) * 100

        # Commission on close
        commission = exit_price * pos.size * self.config.commission_pct
        pnl -= commission
        self.total_commission += commission

        # Calculate holding period
        entry_idx = self.data.index.get_loc(pos.entry_time)
        holding_bars = bar_idx - entry_idx

        # Create trade record
        trade = Trade(
            entry_time=pos.entry_time,
            exit_time=current_time,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            pnl=pnl,
            pnl_pct=pnl_pct,
            commission=commission * 2,  # Entry + exit
            slippage=self._calculate_slippage() * 2,
            exit_reason=reason,
            holding_bars=holding_bars
        )

        self.trades.append(trade)
        self.capital += (pos.entry_price * pos.size) + pnl

        # Remove position
        self.positions.pop(position_idx)

        logger.debug(f"Closed {'LONG' if pos.direction == 1 else 'SHORT'} @ {exit_price:.5f}, "
                    f"PnL: ${pnl:.2f} ({pnl_pct:.2f}%), Reason: {reason}")

    def _close_all_positions(self, bar_idx: int, reason: str) -> None:
        """Close all open positions."""
        while self.positions:
            self._close_position(0, bar_idx, reason)

    def close_position_signal(self, bar_idx: int, reason: str = 'SIGNAL') -> None:
        """
        Close position from strategy signal.

        Args:
            bar_idx: Current bar index
            reason: Exit reason
        """
        if self.positions:
            self._close_position(0, bar_idx, reason)

    def set_stop_loss(self, stop_price: float) -> None:
        """Set stop loss for current position."""
        if self.positions:
            self.positions[-1].stop_loss = stop_price

    def set_take_profit(self, tp_price: float) -> None:
        """Set take profit for current position."""
        if self.positions:
            self.positions[-1].take_profit = tp_price

    def get_current_position(self) -> Optional[Position]:
        """Get current open position."""
        return self.positions[-1] if self.positions else None

    def has_position(self) -> bool:
        """Check if there's an open position."""
        return len(self.positions) > 0

    def get_bar_data(self, bar_idx: int) -> pd.Series:
        """Get data for a specific bar."""
        return self.data.iloc[bar_idx]

    def get_feature(self, bar_idx: int, feature_name: str) -> float:
        """Get a specific feature value."""
        return self.data[feature_name].iloc[bar_idx]

    def _calculate_results(self) -> Dict[str, Any]:
        """Calculate backtest results and metrics."""
        from .metrics import PerformanceMetrics

        equity_series = pd.Series(
            [e[1] for e in self.equity_curve],
            index=[e[0] for e in self.equity_curve]
        )

        trades_df = pd.DataFrame([
            {
                'entry_time': t.entry_time,
                'exit_time': t.exit_time,
                'direction': t.direction,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'size': t.size,
                'pnl': t.pnl,
                'pnl_pct': t.pnl_pct,
                'commission': t.commission,
                'exit_reason': t.exit_reason,
                'holding_bars': t.holding_bars
            }
            for t in self.trades
        ]) if self.trades else pd.DataFrame()

        # Calculate metrics
        metrics = PerformanceMetrics.calculate_all(
            equity_series,
            trades_df,
            self.config.initial_capital,
            self.config.risk_free_rate
        )

        return {
            'equity_curve': equity_series,
            'trades': trades_df,
            'metrics': metrics,
            'initial_capital': self.config.initial_capital,
            'final_equity': self.equity,
            'total_return': self.equity - self.config.initial_capital,
            'total_return_pct': (self.equity / self.config.initial_capital - 1) * 100,
            'max_drawdown': self.max_drawdown * 100,
            'total_commission': self.total_commission,
            'total_slippage': self.total_slippage,
            'n_trades': len(self.trades)
        }


class VectorizedBacktest:
    """
    Vectorized backtesting for faster strategy evaluation.

    Uses numpy operations for speed at the cost of some realism.
    Best for initial strategy screening.
    """

    def __init__(
        self,
        initial_capital: float = 10000,
        commission_pct: float = 0.0,
        spread_pips: float = 0.8,
        pip_value: float = 0.0001
    ):
        """
        Initialize vectorized backtester.

        Args:
            initial_capital: Starting capital
            commission_pct: Commission as percentage
            spread_pips: Spread in pips
            pip_value: Value per pip
        """
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.spread_cost = spread_pips * pip_value

    def run(
        self,
        prices: pd.Series,
        signals: pd.Series,
        position_size: float = 1.0
    ) -> Dict[str, Any]:
        """
        Run vectorized backtest.

        Args:
            prices: Price series
            signals: Signal series (1=long, -1=short, 0=flat)
            position_size: Position size as fraction of capital

        Returns:
            Dictionary with results
        """
        # Align signals
        signals = signals.reindex(prices.index).fillna(0)

        # Calculate returns
        price_returns = prices.pct_change().fillna(0)

        # Position changes
        position_changes = signals.diff().fillna(signals.iloc[0]).abs()

        # Transaction costs
        transaction_costs = position_changes * (self.spread_cost / prices + self.commission_pct)

        # Strategy returns
        strategy_returns = signals.shift(1).fillna(0) * price_returns - transaction_costs

        # Equity curve
        equity = self.initial_capital * (1 + strategy_returns * position_size).cumprod()

        # Calculate metrics
        total_return = (equity.iloc[-1] / self.initial_capital - 1) * 100
        max_drawdown = ((equity.cummax() - equity) / equity.cummax()).max() * 100

        # Sharpe ratio (annualized)
        returns = strategy_returns * position_size
        sharpe = np.sqrt(252) * returns.mean() / (returns.std() + 1e-10)

        return {
            'equity_curve': equity,
            'returns': strategy_returns,
            'total_return_pct': total_return,
            'max_drawdown_pct': max_drawdown,
            'sharpe_ratio': sharpe,
            'n_trades': int(position_changes.sum() / 2)
        }
