"""
Trading Strategies Module
=========================

Collection of trading strategies including:
- Baseline strategies (Mean Reversion, Trend Following)
- ML-based strategies (XGBoost, Random Forest, Ensemble)
- Base classes for custom strategy development
"""

from .base import BaseStrategy
from .baseline import MeanReversionStrategy, TrendFollowingStrategy
from .ml_strategies import XGBoostStrategy, RandomForestStrategy, EnsembleStrategy

__all__ = [
    "BaseStrategy",
    "MeanReversionStrategy",
    "TrendFollowingStrategy",
    "XGBoostStrategy",
    "RandomForestStrategy",
    "EnsembleStrategy"
]
