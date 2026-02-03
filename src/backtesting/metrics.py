"""
Performance Metrics Module
==========================

Comprehensive trading performance metrics and statistical tests.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger


class PerformanceMetrics:
    """
    Calculate comprehensive trading performance metrics.

    Includes:
    - Return metrics (Total, CAGR, monthly)
    - Risk metrics (Sharpe, Sortino, Calmar, Max DD)
    - Trade metrics (Win rate, Profit factor, Expectancy)
    - Statistical tests (t-test, autocorrelation)
    """

    @staticmethod
    def calculate_all(
        equity_curve: pd.Series,
        trades_df: pd.DataFrame,
        initial_capital: float,
        risk_free_rate: float = 0.02
    ) -> Dict[str, Any]:
        """
        Calculate all performance metrics.

        Args:
            equity_curve: Equity curve series
            trades_df: DataFrame of trades
            initial_capital: Starting capital
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Return metrics
        metrics.update(
            PerformanceMetrics._calculate_return_metrics(
                equity_curve, initial_capital
            )
        )

        # Risk metrics
        metrics.update(
            PerformanceMetrics._calculate_risk_metrics(
                equity_curve, risk_free_rate
            )
        )

        # Trade metrics
        if not trades_df.empty:
            metrics.update(
                PerformanceMetrics._calculate_trade_metrics(trades_df)
            )

            # Statistical tests
            metrics.update(
                PerformanceMetrics._calculate_statistical_tests(trades_df)
            )

        return metrics

    @staticmethod
    def _calculate_return_metrics(
        equity_curve: pd.Series,
        initial_capital: float
    ) -> Dict[str, float]:
        """Calculate return-based metrics."""
        final_equity = equity_curve.iloc[-1]
        total_return = (final_equity / initial_capital - 1) * 100

        # Calculate period
        if isinstance(equity_curve.index, pd.DatetimeIndex):
            days = (equity_curve.index[-1] - equity_curve.index[0]).days
            years = max(days / 365.25, 0.01)
        else:
            years = len(equity_curve) / 252  # Assume daily data

        # CAGR
        cagr = ((final_equity / initial_capital) ** (1 / years) - 1) * 100

        # Daily returns
        daily_returns = equity_curve.pct_change().dropna()

        # Monthly returns (approximate)
        monthly_return = daily_returns.mean() * 21 * 100

        return {
            'total_return_pct': total_return,
            'cagr_pct': cagr,
            'avg_monthly_return_pct': monthly_return,
            'final_equity': final_equity,
            'years': years
        }

    @staticmethod
    def _calculate_risk_metrics(
        equity_curve: pd.Series,
        risk_free_rate: float
    ) -> Dict[str, float]:
        """Calculate risk-based metrics."""
        daily_returns = equity_curve.pct_change().dropna()

        # Daily risk-free rate
        daily_rf = (1 + risk_free_rate) ** (1/252) - 1

        # Sharpe Ratio (annualized)
        excess_returns = daily_returns - daily_rf
        sharpe = np.sqrt(252) * excess_returns.mean() / (excess_returns.std() + 1e-10)

        # Sortino Ratio (only downside deviation)
        downside_returns = daily_returns[daily_returns < daily_rf]
        downside_std = np.sqrt((downside_returns ** 2).mean()) if len(downside_returns) > 0 else 1e-10
        sortino = np.sqrt(252) * (daily_returns.mean() - daily_rf) / downside_std

        # Max Drawdown
        cummax = equity_curve.cummax()
        drawdown = (cummax - equity_curve) / cummax
        max_drawdown = drawdown.max() * 100

        # Average Drawdown
        avg_drawdown = drawdown[drawdown > 0].mean() * 100 if (drawdown > 0).any() else 0

        # Calmar Ratio (CAGR / Max DD)
        years = len(daily_returns) / 252
        cagr = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1/years) - 1) * 100
        calmar = cagr / max(max_drawdown, 0.01)

        # Volatility (annualized)
        volatility = daily_returns.std() * np.sqrt(252) * 100

        # Ulcer Index
        squared_drawdowns = drawdown ** 2
        ulcer_index = np.sqrt(squared_drawdowns.mean()) * 100

        return {
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'max_drawdown_pct': max_drawdown,
            'avg_drawdown_pct': avg_drawdown,
            'volatility_pct': volatility,
            'ulcer_index': ulcer_index
        }

    @staticmethod
    def _calculate_trade_metrics(trades_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate trade-based metrics."""
        if trades_df.empty:
            return {}

        n_trades = len(trades_df)
        winning_trades = trades_df[trades_df['pnl'] > 0]
        losing_trades = trades_df[trades_df['pnl'] < 0]

        n_wins = len(winning_trades)
        n_losses = len(losing_trades)

        # Win Rate
        win_rate = (n_wins / n_trades * 100) if n_trades > 0 else 0

        # Average Win/Loss
        avg_win = winning_trades['pnl'].mean() if n_wins > 0 else 0
        avg_loss = abs(losing_trades['pnl'].mean()) if n_losses > 0 else 0

        # Profit Factor
        gross_profit = winning_trades['pnl'].sum() if n_wins > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if n_losses > 0 else 1
        profit_factor = gross_profit / max(gross_loss, 0.01)

        # Risk-Reward Ratio
        risk_reward = avg_win / max(avg_loss, 0.01) if avg_loss > 0 else 0

        # Expectancy (average profit per trade)
        expectancy = trades_df['pnl'].mean()
        expectancy_pct = trades_df['pnl_pct'].mean()

        # Largest win/loss
        max_win = winning_trades['pnl'].max() if n_wins > 0 else 0
        max_loss = losing_trades['pnl'].min() if n_losses > 0 else 0

        # Consecutive wins/losses
        wins_losses = (trades_df['pnl'] > 0).astype(int)
        consecutive = wins_losses.groupby((wins_losses != wins_losses.shift()).cumsum()).cumcount() + 1
        max_consecutive_wins = consecutive[wins_losses == 1].max() if n_wins > 0 else 0
        max_consecutive_losses = consecutive[wins_losses == 0].max() if n_losses > 0 else 0

        # Average holding period
        avg_holding_bars = trades_df['holding_bars'].mean() if 'holding_bars' in trades_df.columns else 0

        # Trade frequency
        if isinstance(trades_df['entry_time'].iloc[0], pd.Timestamp):
            total_days = (trades_df['exit_time'].max() - trades_df['entry_time'].min()).days
            trades_per_day = n_trades / max(total_days, 1)
        else:
            trades_per_day = 0

        return {
            'n_trades': n_trades,
            'n_winning_trades': n_wins,
            'n_losing_trades': n_losses,
            'win_rate_pct': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'risk_reward_ratio': risk_reward,
            'expectancy': expectancy,
            'expectancy_pct': expectancy_pct,
            'max_win': max_win,
            'max_loss': max_loss,
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'avg_holding_bars': avg_holding_bars,
            'trades_per_day': trades_per_day
        }

    @staticmethod
    def _calculate_statistical_tests(trades_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate statistical significance tests."""
        if trades_df.empty or len(trades_df) < 10:
            return {
                't_statistic': 0,
                'p_value': 1.0,
                'returns_autocorr': 0,
                'is_significant': False
            }

        pnl = trades_df['pnl'].values

        # T-test: Are returns significantly different from zero?
        t_stat, p_value = stats.ttest_1samp(pnl, 0)

        # Autocorrelation of returns (detect overfitting)
        if len(pnl) > 2:
            autocorr = pd.Series(pnl).autocorr(lag=1)
        else:
            autocorr = 0

        # Significance at 5% level
        is_significant = p_value < 0.05

        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'returns_autocorr': autocorr if not np.isnan(autocorr) else 0,
            'is_significant': is_significant
        }

    @staticmethod
    def monte_carlo_analysis(
        trades_df: pd.DataFrame,
        initial_capital: float,
        n_simulations: int = 1000,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """
        Perform Monte Carlo analysis on trade results.

        Randomly reorders trades to estimate range of possible outcomes.

        Args:
            trades_df: DataFrame of trades
            initial_capital: Starting capital
            n_simulations: Number of simulations
            confidence_level: Confidence level for intervals

        Returns:
            Dictionary with Monte Carlo results
        """
        if trades_df.empty:
            return {}

        pnl_list = trades_df['pnl'].values
        n_trades = len(pnl_list)

        final_equities = []
        max_drawdowns = []

        for _ in range(n_simulations):
            # Shuffle trade order
            shuffled_pnl = np.random.permutation(pnl_list)

            # Calculate equity curve
            equity = initial_capital + np.cumsum(shuffled_pnl)
            equity = np.insert(equity, 0, initial_capital)

            final_equities.append(equity[-1])

            # Calculate max drawdown
            peak = np.maximum.accumulate(equity)
            drawdown = (peak - equity) / peak
            max_drawdowns.append(drawdown.max())

        final_equities = np.array(final_equities)
        max_drawdowns = np.array(max_drawdowns)

        # Calculate confidence intervals
        alpha = 1 - confidence_level
        lower_idx = int(n_simulations * (alpha / 2))
        upper_idx = int(n_simulations * (1 - alpha / 2))

        sorted_equities = np.sort(final_equities)
        sorted_dd = np.sort(max_drawdowns)

        return {
            'mc_median_equity': np.median(final_equities),
            'mc_mean_equity': np.mean(final_equities),
            'mc_equity_lower': sorted_equities[lower_idx],
            'mc_equity_upper': sorted_equities[upper_idx],
            'mc_median_max_dd': np.median(max_drawdowns) * 100,
            'mc_max_dd_lower': sorted_dd[lower_idx] * 100,
            'mc_max_dd_upper': sorted_dd[upper_idx] * 100,
            'mc_prob_profit': (final_equities > initial_capital).mean() * 100,
            'mc_var_95': np.percentile(final_equities, 5),  # Value at Risk
            'mc_cvar_95': final_equities[final_equities <= np.percentile(final_equities, 5)].mean()  # Expected Shortfall
        }

    @staticmethod
    def compare_to_benchmark(
        equity_curve: pd.Series,
        benchmark: pd.Series,
        risk_free_rate: float = 0.02
    ) -> Dict[str, float]:
        """
        Compare strategy performance to benchmark.

        Args:
            equity_curve: Strategy equity curve
            benchmark: Benchmark price series
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary with comparison metrics
        """
        # Align series
        aligned = pd.DataFrame({
            'strategy': equity_curve,
            'benchmark': benchmark
        }).dropna()

        if len(aligned) < 2:
            return {}

        # Returns
        strat_returns = aligned['strategy'].pct_change().dropna()
        bench_returns = aligned['benchmark'].pct_change().dropna()

        # Beta
        covariance = strat_returns.cov(bench_returns)
        bench_variance = bench_returns.var()
        beta = covariance / bench_variance if bench_variance > 0 else 0

        # Alpha (Jensen's Alpha)
        daily_rf = (1 + risk_free_rate) ** (1/252) - 1
        expected_return = daily_rf + beta * (bench_returns.mean() - daily_rf)
        alpha = (strat_returns.mean() - expected_return) * 252 * 100  # Annualized

        # Information Ratio
        tracking_error = (strat_returns - bench_returns).std() * np.sqrt(252)
        excess_return = (strat_returns.mean() - bench_returns.mean()) * 252
        info_ratio = excess_return / tracking_error if tracking_error > 0 else 0

        # Total returns comparison
        strat_total_return = (aligned['strategy'].iloc[-1] / aligned['strategy'].iloc[0] - 1) * 100
        bench_total_return = (aligned['benchmark'].iloc[-1] / aligned['benchmark'].iloc[0] - 1) * 100

        return {
            'alpha_pct': alpha,
            'beta': beta,
            'information_ratio': info_ratio,
            'tracking_error_pct': tracking_error * 100,
            'strategy_return_pct': strat_total_return,
            'benchmark_return_pct': bench_total_return,
            'excess_return_pct': strat_total_return - bench_total_return
        }

    @staticmethod
    def format_metrics(metrics: Dict[str, Any], format_type: str = 'text') -> str:
        """
        Format metrics for display.

        Args:
            metrics: Metrics dictionary
            format_type: 'text' or 'markdown'

        Returns:
            Formatted string
        """
        if format_type == 'markdown':
            lines = ['## Performance Metrics\n']
            lines.append('| Metric | Value |')
            lines.append('|--------|-------|')
        else:
            lines = ['=' * 50]
            lines.append('Performance Metrics')
            lines.append('=' * 50)

        # Define display groups
        display_order = [
            ('Returns', ['total_return_pct', 'cagr_pct', 'avg_monthly_return_pct']),
            ('Risk', ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'max_drawdown_pct', 'volatility_pct']),
            ('Trades', ['n_trades', 'win_rate_pct', 'profit_factor', 'expectancy', 'risk_reward_ratio']),
            ('Statistics', ['t_statistic', 'p_value', 'is_significant'])
        ]

        for group_name, metric_keys in display_order:
            if format_type == 'markdown':
                lines.append(f'| **{group_name}** | |')
            else:
                lines.append(f'\n{group_name}:')

            for key in metric_keys:
                if key in metrics:
                    value = metrics[key]
                    if isinstance(value, float):
                        if 'pct' in key or 'ratio' in key:
                            formatted = f'{value:.2f}'
                        else:
                            formatted = f'{value:.4f}'
                    else:
                        formatted = str(value)

                    display_name = key.replace('_', ' ').title()

                    if format_type == 'markdown':
                        lines.append(f'| {display_name} | {formatted} |')
                    else:
                        lines.append(f'  {display_name}: {formatted}')

        return '\n'.join(lines)
