#!/usr/bin/env python3
"""
AlgoTrading Pro - Main Entry Point
===================================

Production-grade algorithmic trading system.

Usage:
    python main.py backtest --symbol EURUSD --strategy mean_reversion
    python main.py optimize --symbol EURUSD --strategy ml_xgboost
    python main.py live --symbol EURUSD
    python main.py dashboard

Author: MOUSSAAB
Version: 1.0.0
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys

import pandas as pd
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.data.pipeline import DataPipeline
from src.data.features import FeatureEngineer
from src.data.labels import LabelGenerator
from src.backtesting.engine import BacktestEngine, BacktestConfig
from src.backtesting.optimizer import WalkForwardOptimizer, StrategyOptimizer
from src.backtesting.metrics import PerformanceMetrics
from src.strategies.baseline import MeanReversionStrategy, TrendFollowingStrategy
from src.strategies.ml_strategies import XGBoostStrategy, EnsembleStrategy
from src.risk.manager import RiskManager, RiskLimits
from src.monitoring.logger import TradeLogger
from src.monitoring.alerts import AlertManager


def run_backtest(args):
    """Run backtest for a strategy."""
    logger.info(f"Starting backtest for {args.symbol} with {args.strategy} strategy")

    # Load data
    pipeline = DataPipeline()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)

    df = pipeline.collect_historical_data(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start_date=start_date,
        end_date=end_date
    )

    df = pipeline.clean_data(df)

    # Feature engineering
    feature_eng = FeatureEngineer()
    df = feature_eng.create_all_features(df)

    logger.info(f"Data prepared: {len(df)} bars, {len(feature_eng.feature_names)} features")

    # Select strategy
    if args.strategy == 'mean_reversion':
        strategy = MeanReversionStrategy()
    elif args.strategy == 'trend_following':
        strategy = TrendFollowingStrategy()
    elif args.strategy == 'ml_xgboost':
        strategy = XGBoostStrategy(feature_names=feature_eng.feature_names)

        # Train ML model
        labels = LabelGenerator.classification_labels(df, lookahead=5, threshold=0.001)
        df_train = df.dropna()
        labels_train = labels.loc[df_train.index].dropna()
        df_train = df_train.loc[labels_train.index]

        split_idx = int(len(df_train) * 0.8)
        X_train = df_train[feature_eng.feature_names].iloc[:split_idx]
        y_train = labels_train.iloc[:split_idx]
        X_val = df_train[feature_eng.feature_names].iloc[split_idx:]
        y_val = labels_train.iloc[split_idx:]

        strategy.fit(X_train, y_train, X_val, y_val)
    else:
        logger.error(f"Unknown strategy: {args.strategy}")
        return

    # Configure backtest
    config = BacktestConfig(
        initial_capital=args.capital,
        spread_pips=0.8 if 'USD' in args.symbol else 30,
        commission_pct=0.0
    )

    # Run backtest
    engine = BacktestEngine(config)

    def strategy_func(eng, bar_idx):
        return strategy.get_signal(eng, bar_idx)

    results = engine.run(df, strategy_func)

    # Print results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"\nSymbol: {args.symbol}")
    print(f"Strategy: {args.strategy}")
    print(f"Period: {start_date.date()} to {end_date.date()}")
    print(f"Initial Capital: ${config.initial_capital:,.2f}")
    print(f"\n--- Performance ---")
    print(f"Final Equity: ${results['final_equity']:,.2f}")
    print(f"Total Return: {results['total_return_pct']:.2f}%")
    print(f"Max Drawdown: {results['max_drawdown']:.2f}%")
    print(f"Total Trades: {results['n_trades']}")

    metrics = results['metrics']
    print(f"\n--- Risk Metrics ---")
    print(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
    print(f"Sortino Ratio: {metrics.get('sortino_ratio', 0):.2f}")
    print(f"Win Rate: {metrics.get('win_rate_pct', 0):.1f}%")
    print(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
    print(f"Expectancy: ${metrics.get('expectancy', 0):.2f}")

    print("\n" + "=" * 60)

    # Save results
    if args.output:
        results['equity_curve'].to_csv(f"{args.output}_equity.csv")
        results['trades'].to_csv(f"{args.output}_trades.csv")
        logger.info(f"Results saved to {args.output}")


def run_optimization(args):
    """Run strategy optimization."""
    logger.info(f"Starting optimization for {args.symbol}")

    # Load data
    pipeline = DataPipeline()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)

    df = pipeline.collect_historical_data(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start_date=start_date,
        end_date=end_date
    )

    df = pipeline.clean_data(df)

    # Feature engineering
    feature_eng = FeatureEngineer()
    df = feature_eng.create_all_features(df)

    # Define parameter space
    if args.strategy == 'mean_reversion':
        param_grid = {
            'rsi_period': [10, 14, 21],
            'rsi_oversold': [25, 30, 35],
            'rsi_overbought': [65, 70, 75],
            'atr_sl_multiplier': [1.5, 2.0, 2.5],
            'risk_reward': [1.5, 2.0, 2.5]
        }
        strategy_class = MeanReversionStrategy
    elif args.strategy == 'trend_following':
        param_grid = {
            'fast_ema': [5, 10, 15],
            'slow_ema': [30, 50, 100],
            'adx_threshold': [20, 25, 30],
            'trailing_atr_mult': [2.0, 3.0, 4.0]
        }
        strategy_class = TrendFollowingStrategy
    else:
        logger.error(f"Unknown strategy: {args.strategy}")
        return

    # Run optimization
    config = BacktestConfig(initial_capital=args.capital)
    optimizer = StrategyOptimizer(
        strategy_class=strategy_class,
        data=df,
        backtest_config=config,
        optimization_metric='sharpe_ratio'
    )

    result = optimizer.grid_search(param_grid, train_ratio=0.7)

    # Print results
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"\nBest Parameters: {result.best_params}")
    print(f"Best Score (Sharpe): {result.best_score:.2f}")
    print(f"\n--- In-Sample Metrics ---")
    for key, value in result.in_sample_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

    if result.out_of_sample_metrics:
        print(f"\n--- Out-of-Sample Metrics ---")
        for key, value in result.out_of_sample_metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")

    print("\n" + "=" * 60)


def run_walk_forward(args):
    """Run walk-forward optimization."""
    logger.info(f"Starting walk-forward optimization for {args.symbol}")

    # Load data
    pipeline = DataPipeline()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)

    df = pipeline.collect_historical_data(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start_date=start_date,
        end_date=end_date
    )

    df = pipeline.clean_data(df)
    feature_eng = FeatureEngineer()
    df = feature_eng.create_all_features(df)

    # Parameter space
    param_space = {
        'rsi_period': [14, 21],
        'rsi_oversold': [30],
        'rsi_overbought': [70],
        'atr_sl_multiplier': [2.0],
        'risk_reward': [2.0]
    }

    # Run walk-forward
    config = BacktestConfig(initial_capital=args.capital)
    wf_optimizer = WalkForwardOptimizer(
        strategy_class=MeanReversionStrategy,
        data=df,
        param_space=param_space,
        backtest_config=config,
        train_window=252 * 4,  # 4 hours * 252 = ~6 weeks for H1
        test_window=63 * 4
    )

    results = wf_optimizer.run()

    # Print results
    print("\n" + "=" * 60)
    print("WALK-FORWARD OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"\nWindows: {results['n_windows']}")
    print(f"Total Trades: {results['n_total_trades']}")
    print(f"\nAvg In-Sample Sharpe: {results['avg_in_sample_sharpe']:.2f}")
    print(f"Avg Out-of-Sample Sharpe: {results['avg_out_of_sample_sharpe']:.2f}")
    print(f"Robustness Ratio: {results['robustness_ratio']:.2f}")
    print(f"Is Robust (>0.7): {'YES' if results['is_robust'] else 'NO'}")

    print("\n" + wf_optimizer.get_summary())


def run_dashboard(args):
    """Launch monitoring dashboard."""
    logger.info("Launching dashboard...")

    from src.monitoring.dashboard import TradingDashboard
    from src.monitoring.logger import TradeLogger

    trade_logger = TradeLogger()
    dashboard = TradingDashboard(trade_logger)

    # Save dashboard app
    app_path = dashboard.save_dashboard_app("dashboard_app.py")

    print("\n" + "=" * 60)
    print("DASHBOARD")
    print("=" * 60)
    print(f"\nDashboard app created at: {app_path}")
    print(f"\nTo launch the dashboard, run:")
    print(f"  streamlit run {app_path}")
    print("\n" + "=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AlgoTrading Pro - Algorithmic Trading System"
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Backtest command
    bt_parser = subparsers.add_parser('backtest', help='Run backtest')
    bt_parser.add_argument('--symbol', '-s', default='EURUSD', help='Trading symbol')
    bt_parser.add_argument('--timeframe', '-t', default='H1', help='Timeframe')
    bt_parser.add_argument('--strategy', default='mean_reversion',
                          choices=['mean_reversion', 'trend_following', 'ml_xgboost'],
                          help='Strategy to use')
    bt_parser.add_argument('--capital', '-c', type=float, default=10000, help='Initial capital')
    bt_parser.add_argument('--days', '-d', type=int, default=365, help='Days of data')
    bt_parser.add_argument('--output', '-o', help='Output file prefix')

    # Optimize command
    opt_parser = subparsers.add_parser('optimize', help='Run optimization')
    opt_parser.add_argument('--symbol', '-s', default='EURUSD', help='Trading symbol')
    opt_parser.add_argument('--timeframe', '-t', default='H1', help='Timeframe')
    opt_parser.add_argument('--strategy', default='mean_reversion',
                           choices=['mean_reversion', 'trend_following'],
                           help='Strategy to optimize')
    opt_parser.add_argument('--capital', '-c', type=float, default=10000, help='Initial capital')
    opt_parser.add_argument('--days', '-d', type=int, default=730, help='Days of data')

    # Walk-forward command
    wf_parser = subparsers.add_parser('walkforward', help='Run walk-forward optimization')
    wf_parser.add_argument('--symbol', '-s', default='EURUSD', help='Trading symbol')
    wf_parser.add_argument('--timeframe', '-t', default='H1', help='Timeframe')
    wf_parser.add_argument('--capital', '-c', type=float, default=10000, help='Initial capital')
    wf_parser.add_argument('--days', '-d', type=int, default=730, help='Days of data')

    # Dashboard command
    dash_parser = subparsers.add_parser('dashboard', help='Launch dashboard')

    args = parser.parse_args()

    # Setup logging
    setup_logger()

    if args.command == 'backtest':
        run_backtest(args)
    elif args.command == 'optimize':
        run_optimization(args)
    elif args.command == 'walkforward':
        run_walk_forward(args)
    elif args.command == 'dashboard':
        run_dashboard(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
