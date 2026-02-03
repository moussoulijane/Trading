"""
Execution Module
================

MT5 integration and order execution engine.
"""

from .engine import ExecutionEngine
from .orders import OrderManager

__all__ = ["ExecutionEngine", "OrderManager"]
