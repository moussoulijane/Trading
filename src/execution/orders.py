"""
Order Manager Module
====================

Order tracking and management.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import json
from pathlib import Path

from loguru import logger


@dataclass
class Order:
    """Represents a trading order."""
    id: str
    symbol: str
    type: str  # 'buy' or 'sell'
    volume: float
    entry_price: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    status: str  # 'pending', 'filled', 'cancelled', 'partial'
    created_at: datetime
    filled_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    exit_reason: str = ""
    metadata: Dict = field(default_factory=dict)


class OrderManager:
    """
    Order tracking and management system.

    Handles:
    - Order lifecycle tracking
    - Trade history
    - Performance logging
    """

    def __init__(self, log_dir: Optional[str] = None):
        """
        Initialize Order Manager.

        Args:
            log_dir: Directory for order logs
        """
        self.log_dir = Path(log_dir) if log_dir else Path("logs/orders")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.orders: Dict[str, Order] = {}
        self.trade_history: List[Order] = []
        self._order_counter = 0

        logger.info(f"OrderManager initialized - Log dir: {self.log_dir}")

    def create_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        entry_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        metadata: Optional[Dict] = None
    ) -> Order:
        """
        Create a new order.

        Args:
            symbol: Trading symbol
            order_type: 'buy' or 'sell'
            volume: Position size
            entry_price: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price
            metadata: Additional order metadata

        Returns:
            Created Order object
        """
        self._order_counter += 1
        order_id = f"ORD_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{self._order_counter:04d}"

        order = Order(
            id=order_id,
            symbol=symbol,
            type=order_type,
            volume=volume,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            status='pending',
            created_at=datetime.utcnow(),
            metadata=metadata or {}
        )

        self.orders[order_id] = order
        logger.info(f"Order created: {order_id} - {order_type.upper()} {volume} {symbol} @ {entry_price}")

        return order

    def fill_order(
        self,
        order_id: str,
        executed_price: float,
        slippage: float = 0.0,
        commission: float = 0.0
    ) -> Optional[Order]:
        """
        Mark order as filled.

        Args:
            order_id: Order ID
            executed_price: Actual execution price
            slippage: Price slippage
            commission: Commission charged

        Returns:
            Updated Order or None if not found
        """
        if order_id not in self.orders:
            logger.warning(f"Order not found: {order_id}")
            return None

        order = self.orders[order_id]
        order.status = 'filled'
        order.filled_at = datetime.utcnow()
        order.entry_price = executed_price
        order.slippage = slippage
        order.commission = commission

        logger.info(f"Order filled: {order_id} @ {executed_price}")
        self._log_order(order)

        return order

    def close_order(
        self,
        order_id: str,
        exit_price: float,
        exit_reason: str = "SIGNAL",
        commission: float = 0.0
    ) -> Optional[Order]:
        """
        Close an order.

        Args:
            order_id: Order ID
            exit_price: Exit price
            exit_reason: Reason for closing
            commission: Additional commission

        Returns:
            Updated Order or None if not found
        """
        if order_id not in self.orders:
            logger.warning(f"Order not found: {order_id}")
            return None

        order = self.orders[order_id]
        order.status = 'closed'
        order.closed_at = datetime.utcnow()
        order.exit_price = exit_price
        order.exit_reason = exit_reason
        order.commission += commission

        # Calculate PnL
        if order.type == 'buy':
            order.pnl = (exit_price - order.entry_price) * order.volume * 100000  # Standard lot
        else:
            order.pnl = (order.entry_price - exit_price) * order.volume * 100000

        order.pnl -= order.commission

        # Move to history
        self.trade_history.append(order)
        del self.orders[order_id]

        logger.info(f"Order closed: {order_id} @ {exit_price}, PnL: ${order.pnl:.2f}, Reason: {exit_reason}")
        self._log_order(order)

        return order

    def cancel_order(self, order_id: str, reason: str = "CANCELLED") -> Optional[Order]:
        """
        Cancel a pending order.

        Args:
            order_id: Order ID
            reason: Cancellation reason

        Returns:
            Updated Order or None if not found
        """
        if order_id not in self.orders:
            return None

        order = self.orders[order_id]

        if order.status != 'pending':
            logger.warning(f"Cannot cancel non-pending order: {order_id}")
            return None

        order.status = 'cancelled'
        order.exit_reason = reason
        order.closed_at = datetime.utcnow()

        del self.orders[order_id]

        logger.info(f"Order cancelled: {order_id}, Reason: {reason}")
        return order

    def update_stop_loss(self, order_id: str, new_sl: float) -> Optional[Order]:
        """Update stop loss for an order."""
        if order_id not in self.orders:
            return None

        order = self.orders[order_id]
        old_sl = order.stop_loss
        order.stop_loss = new_sl

        logger.debug(f"Order {order_id} SL updated: {old_sl} -> {new_sl}")
        return order

    def update_take_profit(self, order_id: str, new_tp: float) -> Optional[Order]:
        """Update take profit for an order."""
        if order_id not in self.orders:
            return None

        order = self.orders[order_id]
        old_tp = order.take_profit
        order.take_profit = new_tp

        logger.debug(f"Order {order_id} TP updated: {old_tp} -> {new_tp}")
        return order

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """
        Get all open orders.

        Args:
            symbol: Filter by symbol

        Returns:
            List of open orders
        """
        orders = [o for o in self.orders.values() if o.status == 'filled']

        if symbol:
            orders = [o for o in orders if o.symbol == symbol]

        return orders

    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID."""
        return self.orders.get(order_id)

    def get_trade_history(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Order]:
        """
        Get trade history with optional filters.

        Args:
            symbol: Filter by symbol
            start_date: Start date filter
            end_date: End date filter

        Returns:
            List of historical trades
        """
        trades = self.trade_history.copy()

        if symbol:
            trades = [t for t in trades if t.symbol == symbol]

        if start_date:
            trades = [t for t in trades if t.closed_at and t.closed_at >= start_date]

        if end_date:
            trades = [t for t in trades if t.closed_at and t.closed_at <= end_date]

        return trades

    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate trading statistics.

        Returns:
            Dictionary with trading statistics
        """
        if not self.trade_history:
            return {}

        trades = self.trade_history
        pnls = [t.pnl for t in trades]
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl < 0]

        return {
            'total_trades': len(trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / len(trades) * 100 if trades else 0,
            'total_pnl': sum(pnls),
            'avg_pnl': sum(pnls) / len(trades) if trades else 0,
            'avg_win': sum(t.pnl for t in wins) / len(wins) if wins else 0,
            'avg_loss': sum(t.pnl for t in losses) / len(losses) if losses else 0,
            'largest_win': max(pnls) if pnls else 0,
            'largest_loss': min(pnls) if pnls else 0,
            'profit_factor': abs(sum(t.pnl for t in wins) / sum(t.pnl for t in losses)) if losses and sum(t.pnl for t in losses) != 0 else 0,
            'total_commission': sum(t.commission for t in trades),
            'total_slippage': sum(t.slippage for t in trades),
        }

    def _log_order(self, order: Order) -> None:
        """Log order to file."""
        log_file = self.log_dir / f"orders_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"

        order_data = {
            'id': order.id,
            'symbol': order.symbol,
            'type': order.type,
            'volume': order.volume,
            'entry_price': order.entry_price,
            'exit_price': order.exit_price,
            'stop_loss': order.stop_loss,
            'take_profit': order.take_profit,
            'status': order.status,
            'pnl': order.pnl,
            'commission': order.commission,
            'slippage': order.slippage,
            'exit_reason': order.exit_reason,
            'created_at': order.created_at.isoformat() if order.created_at else None,
            'filled_at': order.filled_at.isoformat() if order.filled_at else None,
            'closed_at': order.closed_at.isoformat() if order.closed_at else None,
            'metadata': order.metadata
        }

        with open(log_file, 'a') as f:
            f.write(json.dumps(order_data) + '\n')

    def load_history(self, date_str: Optional[str] = None) -> None:
        """
        Load order history from file.

        Args:
            date_str: Date string (YYYYMMDD) or None for today
        """
        if date_str is None:
            date_str = datetime.utcnow().strftime('%Y%m%d')

        log_file = self.log_dir / f"orders_{date_str}.jsonl"

        if not log_file.exists():
            return

        with open(log_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                order = Order(
                    id=data['id'],
                    symbol=data['symbol'],
                    type=data['type'],
                    volume=data['volume'],
                    entry_price=data['entry_price'],
                    stop_loss=data['stop_loss'],
                    take_profit=data['take_profit'],
                    status=data['status'],
                    created_at=datetime.fromisoformat(data['created_at']) if data['created_at'] else None,
                    filled_at=datetime.fromisoformat(data['filled_at']) if data['filled_at'] else None,
                    closed_at=datetime.fromisoformat(data['closed_at']) if data['closed_at'] else None,
                    exit_price=data.get('exit_price'),
                    pnl=data.get('pnl', 0),
                    commission=data.get('commission', 0),
                    slippage=data.get('slippage', 0),
                    exit_reason=data.get('exit_reason', ''),
                    metadata=data.get('metadata', {})
                )

                if order.status == 'closed':
                    self.trade_history.append(order)
                else:
                    self.orders[order.id] = order

        logger.info(f"Loaded {len(self.trade_history)} historical trades, {len(self.orders)} active orders")
