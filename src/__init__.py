"""
AlgoTrading Pro - Production-Grade Algorithmic Trading System
=============================================================

A comprehensive algorithmic trading system with:
- Advanced data pipeline with feature engineering
- Sophisticated backtesting with realistic costs
- ML-based trading strategies (XGBoost, Ensemble)
- Risk management module
- MT5 execution engine
- Real-time monitoring dashboard

Author: MOUSSAAB
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "MOUSSAAB"

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
