"""
Unit tests for Backtesting module.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestEngine, BacktestConfig, VectorizedBacktest
from src.backtesting.metrics import PerformanceMetrics


class TestBacktestEngine:
    """Test suite for BacktestEngine class."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return BacktestConfig(
            initial_capital=10000,
            commission_pct=0.0,
            spread_pips=0,
            slippage_pips=0,
            use_monte_carlo_slippage=False
        )

    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data."""
        np.random.seed(42)
        n = 200

        dates = pd.date_range(start='2023-01-01', periods=n, freq='H')
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)

        df = pd.DataFrame({
            'open': close + np.random.randn(n) * 0.1,
            'high': close + np.abs(np.random.randn(n) * 0.3),
            'low': close - np.abs(np.random.randn(n) * 0.3),
            'close': close,
            'volume': np.random.randint(1000, 10000, n)
        }, index=dates)

        # Add indicators for strategy
        df['rsi_14'] = 50 + np.random.randn(n) * 20
        df['atr'] = 0.5

        return df

    def test_init(self, config):
        """Test engine initialization."""
        engine = BacktestEngine(config)

        assert engine.capital == config.initial_capital
        assert engine.equity == config.initial_capital
        assert len(engine.positions) == 0
        assert len(engine.trades) == 0

    def test_reset(self, config):
        """Test engine reset."""
        engine = BacktestEngine(config)
        engine.capital = 5000
        engine.trades.append({})

        engine.reset()

        assert engine.capital == config.initial_capital
        assert len(engine.trades) == 0

    def test_simple_strategy(self, config, sample_data):
        """Test running a simple strategy."""
        engine = BacktestEngine(config)

        # Simple strategy: buy at bar 50, sell at bar 100
        def strategy(eng, bar_idx):
            if bar_idx == 50 and not eng.has_position():
                return 1  # Buy
            if bar_idx == 100 and eng.has_position():
                eng.close_position_signal(bar_idx, 'TEST')
            return 0

        results = engine.run(sample_data, strategy)

        assert 'equity_curve' in results
        assert 'trades' in results
        assert 'metrics' in results
        assert len(results['trades']) == 1

    def test_no_trades_strategy(self, config, sample_data):
        """Test strategy that makes no trades."""
        engine = BacktestEngine(config)

        def strategy(eng, bar_idx):
            return 0  # Always hold

        results = engine.run(sample_data, strategy)

        assert results['n_trades'] == 0
        assert results['final_equity'] == config.initial_capital

    def test_equity_tracking(self, config, sample_data):
        """Test equity curve tracking."""
        engine = BacktestEngine(config)

        def strategy(eng, bar_idx):
            if bar_idx == 10:
                return 1
            return 0

        results = engine.run(sample_data, strategy)

        assert len(results['equity_curve']) == len(sample_data)
        assert results['equity_curve'].iloc[0] == config.initial_capital

    def test_drawdown_calculation(self, config, sample_data):
        """Test max drawdown calculation."""
        engine = BacktestEngine(config)

        # Strategy that will experience drawdown
        def strategy(eng, bar_idx):
            if bar_idx == 10:
                return 1
            if bar_idx == 50:
                eng.close_position_signal(bar_idx, 'TEST')
            return 0

        results = engine.run(sample_data, strategy)

        # Max drawdown should be calculated
        assert 'max_drawdown' in results
        assert results['max_drawdown'] >= 0


class TestVectorizedBacktest:
    """Test suite for VectorizedBacktest class."""

    @pytest.fixture
    def sample_prices(self):
        """Create sample price series."""
        np.random.seed(42)
        n = 200

        dates = pd.date_range(start='2023-01-01', periods=n, freq='H')
        prices = 100 + np.cumsum(np.random.randn(n) * 0.5)

        return pd.Series(prices, index=dates)

    def test_init(self):
        """Test initialization."""
        bt = VectorizedBacktest(initial_capital=10000)

        assert bt.initial_capital == 10000

    def test_simple_long_only(self, sample_prices):
        """Test simple long-only strategy."""
        bt = VectorizedBacktest(initial_capital=10000, spread_pips=0)

        # Always long
        signals = pd.Series(1, index=sample_prices.index)

        results = bt.run(sample_prices, signals)

        assert 'equity_curve' in results
        assert 'total_return_pct' in results
        assert 'sharpe_ratio' in results

    def test_alternating_signals(self, sample_prices):
        """Test alternating buy/sell signals."""
        bt = VectorizedBacktest(initial_capital=10000, spread_pips=0)

        signals = pd.Series(
            np.where(np.arange(len(sample_prices)) % 20 < 10, 1, -1),
            index=sample_prices.index
        )

        results = bt.run(sample_prices, signals)

        assert results['n_trades'] > 0


class TestPerformanceMetrics:
    """Test suite for PerformanceMetrics class."""

    @pytest.fixture
    def sample_equity(self):
        """Create sample equity curve."""
        np.random.seed(42)
        n = 252  # ~1 year

        dates = pd.date_range(start='2023-01-01', periods=n, freq='D')
        returns = np.random.randn(n) * 0.01 + 0.0003  # Slight positive drift
        equity = 10000 * (1 + returns).cumprod()

        return pd.Series(equity, index=dates)

    @pytest.fixture
    def sample_trades(self):
        """Create sample trades DataFrame."""
        n_trades = 50
        wins = np.random.choice([True, False], n_trades, p=[0.55, 0.45])

        pnl = np.where(wins, np.random.uniform(50, 200, n_trades),
                       -np.random.uniform(30, 150, n_trades))

        return pd.DataFrame({
            'entry_time': pd.date_range('2023-01-01', periods=n_trades, freq='D'),
            'exit_time': pd.date_range('2023-01-02', periods=n_trades, freq='D'),
            'pnl': pnl,
            'pnl_pct': pnl / 10000 * 100,
            'holding_bars': np.random.randint(1, 24, n_trades)
        })

    def test_calculate_all(self, sample_equity, sample_trades):
        """Test full metrics calculation."""
        metrics = PerformanceMetrics.calculate_all(
            sample_equity, sample_trades, 10000, 0.02
        )

        assert 'total_return_pct' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown_pct' in metrics
        assert 'win_rate_pct' in metrics
        assert 'profit_factor' in metrics

    def test_sharpe_ratio(self, sample_equity):
        """Test Sharpe ratio calculation."""
        metrics = PerformanceMetrics._calculate_risk_metrics(sample_equity, 0.02)

        # Sharpe should be a reasonable number
        assert -5 < metrics['sharpe_ratio'] < 10

    def test_max_drawdown(self, sample_equity):
        """Test max drawdown calculation."""
        metrics = PerformanceMetrics._calculate_risk_metrics(sample_equity, 0.02)

        assert 0 <= metrics['max_drawdown_pct'] <= 100

    def test_trade_metrics(self, sample_trades):
        """Test trade-based metrics."""
        metrics = PerformanceMetrics._calculate_trade_metrics(sample_trades)

        assert metrics['n_trades'] == len(sample_trades)
        assert 0 <= metrics['win_rate_pct'] <= 100
        assert metrics['profit_factor'] >= 0

    def test_statistical_tests(self, sample_trades):
        """Test statistical significance tests."""
        metrics = PerformanceMetrics._calculate_statistical_tests(sample_trades)

        assert 't_statistic' in metrics
        assert 'p_value' in metrics
        assert 0 <= metrics['p_value'] <= 1

    def test_monte_carlo_analysis(self, sample_trades):
        """Test Monte Carlo analysis."""
        mc_results = PerformanceMetrics.monte_carlo_analysis(
            sample_trades, 10000, n_simulations=100
        )

        assert 'mc_median_equity' in mc_results
        assert 'mc_prob_profit' in mc_results
        assert 0 <= mc_results['mc_prob_profit'] <= 100

    def test_empty_trades(self):
        """Test handling of empty trades."""
        empty_trades = pd.DataFrame()
        metrics = PerformanceMetrics._calculate_trade_metrics(empty_trades)

        assert metrics == {}
