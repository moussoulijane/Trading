"""
Execution Engine Module
=======================

MT5 integration for live trading execution.
"""

import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from ..utils.config import get_config


@dataclass
class OrderResult:
    """Result of an order execution."""
    success: bool
    order_id: Optional[int] = None
    position_id: Optional[int] = None
    executed_price: float = 0.0
    executed_volume: float = 0.0
    error_code: Optional[int] = None
    error_message: Optional[str] = None
    slippage: float = 0.0
    commission: float = 0.0
    timestamp: Optional[datetime] = None


@dataclass
class Position:
    """Represents an open position."""
    ticket: int
    symbol: str
    type: int  # 0=buy, 1=sell
    volume: float
    open_price: float
    open_time: datetime
    stop_loss: float
    take_profit: float
    profit: float
    swap: float
    comment: str


class ExecutionEngine:
    """
    MT5 execution engine for live trading.

    Handles:
    - Connection to MT5 terminal
    - Order placement and management
    - Position monitoring
    - Real-time data streaming
    """

    def __init__(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        timeout: int = 60000,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        """
        Initialize Execution Engine.

        Args:
            login: MT5 account number
            password: MT5 password
            server: MT5 server name
            timeout: Connection timeout in milliseconds
            max_retries: Maximum retry attempts
            retry_delay: Delay between retries in seconds
        """
        # Load from environment if not provided
        self.login = login or int(os.getenv('MT5_LOGIN', 0))
        self.password = password or os.getenv('MT5_PASSWORD', '')
        self.server = server or os.getenv('MT5_SERVER', get_config('mt5.server', 'XM-Real'))
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.mt5 = None
        self.is_connected = False
        self._last_error = None

        logger.info(f"ExecutionEngine initialized for server: {self.server}")

    def connect(self) -> bool:
        """
        Connect to MT5 terminal.

        Returns:
            True if connected successfully
        """
        try:
            import MetaTrader5 as mt5
            self.mt5 = mt5
        except ImportError:
            logger.error("MetaTrader5 package not installed")
            return False

        # Initialize MT5
        if not self.mt5.initialize(
            login=self.login,
            password=self.password,
            server=self.server,
            timeout=self.timeout
        ):
            error = self.mt5.last_error()
            logger.error(f"MT5 initialization failed: {error}")
            self._last_error = error
            return False

        # Verify connection
        account_info = self.mt5.account_info()
        if account_info is None:
            logger.error("Failed to get account info")
            return False

        self.is_connected = True
        logger.info(f"Connected to MT5 - Account: {account_info.login}, "
                   f"Balance: ${account_info.balance:,.2f}, "
                   f"Leverage: 1:{account_info.leverage}")

        return True

    def disconnect(self) -> None:
        """Disconnect from MT5."""
        if self.mt5 and self.is_connected:
            self.mt5.shutdown()
            self.is_connected = False
            logger.info("Disconnected from MT5")

    def _ensure_connected(self) -> bool:
        """Ensure connection is active."""
        if not self.is_connected:
            return self.connect()
        return True

    def place_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        price: Optional[float] = None,
        deviation: int = 20,
        comment: str = "AlgoTrading"
    ) -> OrderResult:
        """
        Place a trading order.

        Args:
            symbol: Trading symbol (e.g., 'EURUSD')
            order_type: 'buy' or 'sell'
            volume: Position size in lots
            stop_loss: Stop loss price
            take_profit: Take profit price
            price: Limit/stop price (for pending orders)
            deviation: Maximum price deviation in points
            comment: Order comment

        Returns:
            OrderResult with execution details
        """
        if not self._ensure_connected():
            return OrderResult(
                success=False,
                error_message="Not connected to MT5"
            )

        # Get symbol info
        symbol_info = self.mt5.symbol_info(symbol)
        if symbol_info is None:
            return OrderResult(
                success=False,
                error_message=f"Symbol {symbol} not found"
            )

        if not symbol_info.visible:
            if not self.mt5.symbol_select(symbol, True):
                return OrderResult(
                    success=False,
                    error_message=f"Failed to select symbol {symbol}"
                )

        # Get current price
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            return OrderResult(
                success=False,
                error_message="Failed to get price"
            )

        # Determine order type and price
        if order_type.lower() == 'buy':
            mt5_type = self.mt5.ORDER_TYPE_BUY
            exec_price = tick.ask
        else:
            mt5_type = self.mt5.ORDER_TYPE_SELL
            exec_price = tick.bid

        # Build request
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": mt5_type,
            "price": exec_price,
            "deviation": deviation,
            "magic": 123456,  # Magic number for identification
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }

        if stop_loss is not None:
            request["sl"] = stop_loss
        if take_profit is not None:
            request["tp"] = take_profit

        # Execute with retries
        for attempt in range(self.max_retries):
            result = self.mt5.order_send(request)

            if result is None:
                error = self.mt5.last_error()
                logger.warning(f"Order send failed (attempt {attempt + 1}): {error}")
                time.sleep(self.retry_delay * (2 ** attempt))
                continue

            if result.retcode == self.mt5.TRADE_RETCODE_DONE:
                slippage = abs(result.price - exec_price)

                logger.info(f"Order executed: {order_type.upper()} {volume} {symbol} @ {result.price}")

                return OrderResult(
                    success=True,
                    order_id=result.order,
                    position_id=result.deal,
                    executed_price=result.price,
                    executed_volume=result.volume,
                    slippage=slippage,
                    commission=result.commission if hasattr(result, 'commission') else 0,
                    timestamp=datetime.utcnow()
                )

            logger.warning(f"Order rejected (attempt {attempt + 1}): "
                          f"code={result.retcode}, comment={result.comment}")
            time.sleep(self.retry_delay * (2 ** attempt))

        return OrderResult(
            success=False,
            error_code=result.retcode if result else None,
            error_message=result.comment if result else "Max retries exceeded"
        )

    def close_position(
        self,
        position_id: int,
        volume: Optional[float] = None,
        deviation: int = 20
    ) -> OrderResult:
        """
        Close an open position.

        Args:
            position_id: Position ticket to close
            volume: Volume to close (None = full position)
            deviation: Maximum price deviation

        Returns:
            OrderResult with execution details
        """
        if not self._ensure_connected():
            return OrderResult(
                success=False,
                error_message="Not connected to MT5"
            )

        # Get position
        positions = self.mt5.positions_get(ticket=position_id)
        if not positions:
            return OrderResult(
                success=False,
                error_message=f"Position {position_id} not found"
            )

        position = positions[0]
        close_volume = volume or position.volume

        # Get current price
        tick = self.mt5.symbol_info_tick(position.symbol)
        if tick is None:
            return OrderResult(
                success=False,
                error_message="Failed to get price"
            )

        # Determine close direction
        if position.type == 0:  # Buy position
            close_type = self.mt5.ORDER_TYPE_SELL
            close_price = tick.bid
        else:  # Sell position
            close_type = self.mt5.ORDER_TYPE_BUY
            close_price = tick.ask

        # Build close request
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": close_volume,
            "type": close_type,
            "position": position_id,
            "price": close_price,
            "deviation": deviation,
            "magic": 123456,
            "comment": "Close position",
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }

        # Execute
        result = self.mt5.order_send(request)

        if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
            logger.info(f"Position {position_id} closed @ {result.price}")
            return OrderResult(
                success=True,
                order_id=result.order,
                executed_price=result.price,
                executed_volume=result.volume,
                timestamp=datetime.utcnow()
            )

        return OrderResult(
            success=False,
            error_code=result.retcode if result else None,
            error_message=result.comment if result else "Close failed"
        )

    def modify_position(
        self,
        position_id: int,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> OrderResult:
        """
        Modify stop loss and take profit of a position.

        Args:
            position_id: Position ticket to modify
            stop_loss: New stop loss price
            take_profit: New take profit price

        Returns:
            OrderResult with execution details
        """
        if not self._ensure_connected():
            return OrderResult(
                success=False,
                error_message="Not connected to MT5"
            )

        # Get position
        positions = self.mt5.positions_get(ticket=position_id)
        if not positions:
            return OrderResult(
                success=False,
                error_message=f"Position {position_id} not found"
            )

        position = positions[0]

        # Build modify request
        request = {
            "action": self.mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": position_id,
            "sl": stop_loss if stop_loss is not None else position.sl,
            "tp": take_profit if take_profit is not None else position.tp,
        }

        result = self.mt5.order_send(request)

        if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
            logger.info(f"Position {position_id} modified: SL={stop_loss}, TP={take_profit}")
            return OrderResult(
                success=True,
                position_id=position_id,
                timestamp=datetime.utcnow()
            )

        return OrderResult(
            success=False,
            error_code=result.retcode if result else None,
            error_message=result.comment if result else "Modify failed"
        )

    def get_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """
        Get all open positions.

        Args:
            symbol: Filter by symbol (optional)

        Returns:
            List of Position objects
        """
        if not self._ensure_connected():
            return []

        if symbol:
            positions = self.mt5.positions_get(symbol=symbol)
        else:
            positions = self.mt5.positions_get()

        if positions is None:
            return []

        return [
            Position(
                ticket=p.ticket,
                symbol=p.symbol,
                type=p.type,
                volume=p.volume,
                open_price=p.price_open,
                open_time=datetime.fromtimestamp(p.time),
                stop_loss=p.sl,
                take_profit=p.tp,
                profit=p.profit,
                swap=p.swap,
                comment=p.comment
            )
            for p in positions
        ]

    def get_account_info(self) -> Optional[Dict]:
        """
        Get account information.

        Returns:
            Dictionary with account details
        """
        if not self._ensure_connected():
            return None

        info = self.mt5.account_info()
        if info is None:
            return None

        return {
            'login': info.login,
            'balance': info.balance,
            'equity': info.equity,
            'margin': info.margin,
            'free_margin': info.margin_free,
            'margin_level': info.margin_level,
            'leverage': info.leverage,
            'profit': info.profit,
            'currency': info.currency,
            'server': info.server,
            'trade_allowed': info.trade_allowed,
        }

    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        """
        Get symbol information.

        Args:
            symbol: Trading symbol

        Returns:
            Dictionary with symbol details
        """
        if not self._ensure_connected():
            return None

        info = self.mt5.symbol_info(symbol)
        if info is None:
            return None

        return {
            'symbol': info.name,
            'bid': info.bid,
            'ask': info.ask,
            'spread': info.spread,
            'digits': info.digits,
            'point': info.point,
            'volume_min': info.volume_min,
            'volume_max': info.volume_max,
            'volume_step': info.volume_step,
            'trade_tick_value': info.trade_tick_value,
            'trade_tick_size': info.trade_tick_size,
        }

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        """
        Get current bid/ask price.

        Args:
            symbol: Trading symbol

        Returns:
            Tuple of (bid, ask) or None
        """
        if not self._ensure_connected():
            return None

        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            return None

        return (tick.bid, tick.ask)

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
