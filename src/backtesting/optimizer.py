"""
Strategy Optimization Module
============================

Walk-forward optimization and hyperparameter tuning for trading strategies.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import warnings

import numpy as np
import pandas as pd
from loguru import logger

from .engine import BacktestEngine, BacktestConfig
from .metrics import PerformanceMetrics


@dataclass
class OptimizationResult:
    """Results from strategy optimization."""
    best_params: Dict[str, Any]
    best_score: float
    all_results: List[Dict[str, Any]]
    optimization_metric: str
    in_sample_metrics: Dict[str, Any]
    out_of_sample_metrics: Optional[Dict[str, Any]]


class StrategyOptimizer:
    """
    Hyperparameter optimization for trading strategies.

    Supports:
    - Grid search
    - Random search
    - Bayesian optimization (via Optuna)
    """

    def __init__(
        self,
        strategy_class: Type,
        data: pd.DataFrame,
        backtest_config: Optional[BacktestConfig] = None,
        optimization_metric: str = 'sharpe_ratio'
    ):
        """
        Initialize optimizer.

        Args:
            strategy_class: Strategy class to optimize
            data: OHLCV data with features
            backtest_config: Backtesting configuration
            optimization_metric: Metric to optimize
        """
        self.strategy_class = strategy_class
        self.data = data
        self.backtest_config = backtest_config or BacktestConfig()
        self.optimization_metric = optimization_metric
        self.results_history: List[Dict] = []

    def grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        train_ratio: float = 0.7
    ) -> OptimizationResult:
        """
        Perform grid search optimization.

        Args:
            param_grid: Dictionary of parameter names to lists of values
            train_ratio: Ratio of data to use for training

        Returns:
            OptimizationResult with best parameters
        """
        # Split data
        split_idx = int(len(self.data) * train_ratio)
        train_data = self.data.iloc[:split_idx]
        test_data = self.data.iloc[split_idx:]

        # Generate all parameter combinations
        param_combinations = self._generate_combinations(param_grid)
        n_combinations = len(param_combinations)

        logger.info(f"Starting grid search: {n_combinations} combinations")

        best_score = -np.inf
        best_params = None
        all_results = []

        for i, params in enumerate(param_combinations):
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{n_combinations}")

            # Run backtest with these parameters
            try:
                score, metrics = self._evaluate_params(params, train_data)

                result = {
                    'params': params,
                    'score': score,
                    'metrics': metrics
                }
                all_results.append(result)
                self.results_history.append(result)

                if score > best_score:
                    best_score = score
                    best_params = params

            except Exception as e:
                logger.warning(f"Error with params {params}: {e}")
                continue

        # Evaluate best params on test set
        out_of_sample_metrics = None
        if best_params is not None:
            _, out_of_sample_metrics = self._evaluate_params(best_params, test_data)

        # Get in-sample metrics for best params
        _, in_sample_metrics = self._evaluate_params(best_params, train_data)

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=all_results,
            optimization_metric=self.optimization_metric,
            in_sample_metrics=in_sample_metrics,
            out_of_sample_metrics=out_of_sample_metrics
        )

    def bayesian_optimization(
        self,
        param_space: Dict[str, Any],
        n_trials: int = 100,
        train_ratio: float = 0.7,
        timeout: Optional[int] = None
    ) -> OptimizationResult:
        """
        Perform Bayesian optimization using Optuna.

        Args:
            param_space: Dictionary defining parameter search space
            n_trials: Number of optimization trials
            train_ratio: Ratio of data for training
            timeout: Optional timeout in seconds

        Returns:
            OptimizationResult with best parameters
        """
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.error("Optuna not installed. Please install: pip install optuna")
            raise

        # Split data
        split_idx = int(len(self.data) * train_ratio)
        train_data = self.data.iloc[:split_idx]
        test_data = self.data.iloc[split_idx:]

        def objective(trial: optuna.Trial) -> float:
            # Sample parameters
            params = {}
            for param_name, param_def in param_space.items():
                if param_def['type'] == 'int':
                    params[param_name] = trial.suggest_int(
                        param_name, param_def['low'], param_def['high']
                    )
                elif param_def['type'] == 'float':
                    if param_def.get('log', False):
                        params[param_name] = trial.suggest_float(
                            param_name, param_def['low'], param_def['high'], log=True
                        )
                    else:
                        params[param_name] = trial.suggest_float(
                            param_name, param_def['low'], param_def['high']
                        )
                elif param_def['type'] == 'categorical':
                    params[param_name] = trial.suggest_categorical(
                        param_name, param_def['choices']
                    )

            try:
                score, metrics = self._evaluate_params(params, train_data)

                # Store in history
                self.results_history.append({
                    'params': params,
                    'score': score,
                    'metrics': metrics
                })

                return score

            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return -np.inf

        # Create study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, timeout=timeout)

        best_params = study.best_params
        best_score = study.best_value

        # Evaluate on test set
        _, out_of_sample_metrics = self._evaluate_params(best_params, test_data)
        _, in_sample_metrics = self._evaluate_params(best_params, train_data)

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=self.results_history,
            optimization_metric=self.optimization_metric,
            in_sample_metrics=in_sample_metrics,
            out_of_sample_metrics=out_of_sample_metrics
        )

    def _evaluate_params(
        self,
        params: Dict[str, Any],
        data: pd.DataFrame
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate a set of parameters.

        Args:
            params: Strategy parameters
            data: Data to backtest on

        Returns:
            Tuple of (optimization metric score, all metrics)
        """
        # Create strategy instance
        strategy = self.strategy_class(**params)

        # Create backtest engine
        engine = BacktestEngine(self.backtest_config)

        # Run backtest
        def strategy_func(eng, bar_idx):
            return strategy.get_signal(eng, bar_idx)

        results = engine.run(data, strategy_func)

        # Get optimization metric
        metrics = results['metrics']
        score = metrics.get(self.optimization_metric, 0)

        # Handle edge cases
        if np.isnan(score) or np.isinf(score):
            score = -np.inf

        return score, metrics

    def _generate_combinations(
        self,
        param_grid: Dict[str, List[Any]]
    ) -> List[Dict[str, Any]]:
        """Generate all parameter combinations for grid search."""
        import itertools

        keys = list(param_grid.keys())
        values = list(param_grid.values())

        combinations = []
        for combo in itertools.product(*values):
            combinations.append(dict(zip(keys, combo)))

        return combinations


class WalkForwardOptimizer:
    """
    Walk-forward optimization for robust strategy evaluation.

    Reoptimizes parameters on rolling windows to prevent overfitting
    and simulate realistic trading conditions.
    """

    def __init__(
        self,
        strategy_class: Type,
        data: pd.DataFrame,
        param_space: Dict[str, List[Any]],
        backtest_config: Optional[BacktestConfig] = None,
        optimization_metric: str = 'sharpe_ratio',
        train_window: int = 252,  # ~1 year of daily data
        test_window: int = 63,    # ~3 months
        min_trades_per_window: int = 20
    ):
        """
        Initialize walk-forward optimizer.

        Args:
            strategy_class: Strategy class to optimize
            data: Full OHLCV dataset
            param_space: Parameter search space
            backtest_config: Backtesting configuration
            optimization_metric: Metric to optimize
            train_window: Training window size in bars
            test_window: Testing window size in bars
            min_trades_per_window: Minimum trades required per window
        """
        self.strategy_class = strategy_class
        self.data = data
        self.param_space = param_space
        self.backtest_config = backtest_config or BacktestConfig()
        self.optimization_metric = optimization_metric
        self.train_window = train_window
        self.test_window = test_window
        self.min_trades_per_window = min_trades_per_window

        self.window_results: List[Dict] = []
        self.combined_equity: Optional[pd.Series] = None

    def run(self) -> Dict[str, Any]:
        """
        Run walk-forward optimization.

        Returns:
            Dictionary with walk-forward results
        """
        n_bars = len(self.data)
        total_window = self.train_window + self.test_window

        if n_bars < total_window:
            raise ValueError(f"Insufficient data: need {total_window} bars, have {n_bars}")

        n_windows = (n_bars - self.train_window) // self.test_window
        logger.info(f"Running walk-forward with {n_windows} windows")

        all_oos_trades = []
        all_oos_equity = []
        window_metrics = []

        current_idx = 0

        for window_num in range(n_windows):
            train_start = current_idx
            train_end = train_start + self.train_window
            test_start = train_end
            test_end = min(test_start + self.test_window, n_bars)

            if test_end <= test_start:
                break

            train_data = self.data.iloc[train_start:train_end]
            test_data = self.data.iloc[test_start:test_end]

            logger.info(f"Window {window_num + 1}/{n_windows}: "
                       f"Train [{train_start}:{train_end}], Test [{test_start}:{test_end}]")

            # Optimize on training data
            optimizer = StrategyOptimizer(
                self.strategy_class,
                train_data,
                self.backtest_config,
                self.optimization_metric
            )

            opt_result = optimizer.grid_search(self.param_space, train_ratio=1.0)
            best_params = opt_result.best_params

            if best_params is None:
                logger.warning(f"No valid parameters found for window {window_num + 1}")
                current_idx = test_start
                continue

            # Test on out-of-sample data
            strategy = self.strategy_class(**best_params)
            engine = BacktestEngine(self.backtest_config)

            def strategy_func(eng, bar_idx):
                return strategy.get_signal(eng, bar_idx)

            oos_results = engine.run(test_data, strategy_func)

            # Store results
            window_result = {
                'window': window_num + 1,
                'train_start': train_data.index[0],
                'train_end': train_data.index[-1],
                'test_start': test_data.index[0],
                'test_end': test_data.index[-1],
                'best_params': best_params,
                'in_sample_metrics': opt_result.in_sample_metrics,
                'out_of_sample_metrics': oos_results['metrics'],
                'n_oos_trades': oos_results['n_trades']
            }

            self.window_results.append(window_result)
            window_metrics.append(oos_results['metrics'])

            # Collect OOS data
            if not oos_results['trades'].empty:
                all_oos_trades.append(oos_results['trades'])

            if not oos_results['equity_curve'].empty:
                all_oos_equity.append(oos_results['equity_curve'])

            current_idx = test_start

        # Combine all OOS results
        combined_results = self._combine_results(
            all_oos_trades, all_oos_equity, window_metrics
        )

        return combined_results

    def _combine_results(
        self,
        all_trades: List[pd.DataFrame],
        all_equity: List[pd.Series],
        window_metrics: List[Dict]
    ) -> Dict[str, Any]:
        """Combine results from all walk-forward windows."""
        # Combine trades
        if all_trades:
            combined_trades = pd.concat(all_trades, ignore_index=True)
        else:
            combined_trades = pd.DataFrame()

        # Combine equity curves
        if all_equity:
            # Chain equity curves
            self.combined_equity = pd.concat(all_equity)

            # Calculate combined metrics
            combined_metrics = PerformanceMetrics.calculate_all(
                self.combined_equity,
                combined_trades,
                self.backtest_config.initial_capital,
                self.backtest_config.risk_free_rate
            )
        else:
            combined_metrics = {}

        # Calculate performance degradation
        is_metrics = [w.get('in_sample_metrics', {}) for w in self.window_results]
        oos_metrics = [w.get('out_of_sample_metrics', {}) for w in self.window_results]

        is_sharpes = [m.get('sharpe_ratio', 0) for m in is_metrics if m]
        oos_sharpes = [m.get('sharpe_ratio', 0) for m in oos_metrics if m]

        avg_is_sharpe = np.mean(is_sharpes) if is_sharpes else 0
        avg_oos_sharpe = np.mean(oos_sharpes) if oos_sharpes else 0

        # OOS / IS ratio (should be > 0.7 for robust strategy)
        robustness_ratio = avg_oos_sharpe / max(avg_is_sharpe, 0.01)

        return {
            'window_results': self.window_results,
            'combined_trades': combined_trades,
            'combined_equity': self.combined_equity,
            'combined_metrics': combined_metrics,
            'n_windows': len(self.window_results),
            'n_total_trades': len(combined_trades),
            'avg_in_sample_sharpe': avg_is_sharpe,
            'avg_out_of_sample_sharpe': avg_oos_sharpe,
            'robustness_ratio': robustness_ratio,
            'is_robust': robustness_ratio >= 0.7
        }

    def get_summary(self) -> str:
        """Generate summary report of walk-forward results."""
        lines = ['=' * 60]
        lines.append('Walk-Forward Optimization Summary')
        lines.append('=' * 60)

        for w in self.window_results:
            lines.append(f"\nWindow {w['window']}:")
            lines.append(f"  Train: {w['train_start']} to {w['train_end']}")
            lines.append(f"  Test:  {w['test_start']} to {w['test_end']}")
            lines.append(f"  Params: {w['best_params']}")

            is_metrics = w.get('in_sample_metrics', {})
            oos_metrics = w.get('out_of_sample_metrics', {})

            lines.append(f"  In-Sample Sharpe:  {is_metrics.get('sharpe_ratio', 0):.2f}")
            lines.append(f"  Out-of-Sample Sharpe: {oos_metrics.get('sharpe_ratio', 0):.2f}")
            lines.append(f"  OOS Trades: {w['n_oos_trades']}")

        return '\n'.join(lines)
