"""
Risk Management Module
======================

Comprehensive risk management for trading including:
- Position sizing (Kelly, Fixed Fractional)
- Risk limits (daily loss, max positions)
- Trade validation
- Correlation management
"""

from .manager import RiskManager
from .sizing import PositionSizer

__all__ = ["RiskManager", "PositionSizer"]
