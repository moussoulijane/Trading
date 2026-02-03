"""
Trade Logger Module
===================

Comprehensive trade logging and analysis.
"""

from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import sqlite3

import pandas as pd
from loguru import logger


class TradeLogger:
    """
    Trade logging system with SQLite storage.

    Handles:
    - Trade recording
    - Performance tracking
    - Report generation
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize Trade Logger.

        Args:
            db_path: Path to SQLite database
        """
        if db_path is None:
            db_path = Path(__file__).parent.parent.parent / "data" / "trading_metrics.db"
        else:
            db_path = Path(db_path)

        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)

        self._init_database()
        logger.info(f"TradeLogger initialized - DB: {self.db_path}")

    def _init_database(self) -> None:
        """Initialize database tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Trades table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT UNIQUE,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                volume REAL NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                stop_loss REAL,
                take_profit REAL,
                entry_time TIMESTAMP NOT NULL,
                exit_time TIMESTAMP,
                pnl REAL,
                commission REAL DEFAULT 0,
                slippage REAL DEFAULT 0,
                exit_reason TEXT,
                strategy TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Daily metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date DATE UNIQUE NOT NULL,
                starting_equity REAL,
                ending_equity REAL,
                high_equity REAL,
                low_equity REAL,
                total_pnl REAL,
                total_trades INTEGER,
                winning_trades INTEGER,
                losing_trades INTEGER,
                total_commission REAL,
                max_drawdown REAL,
                sharpe_ratio REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Equity snapshots table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP NOT NULL,
                equity REAL NOT NULL,
                open_positions INTEGER DEFAULT 0,
                unrealized_pnl REAL DEFAULT 0
            )
        """)

        # Alerts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP NOT NULL,
                alert_type TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT,
                data TEXT
            )
        """)

        conn.commit()
        conn.close()

    def log_trade(
        self,
        trade_id: str,
        symbol: str,
        direction: str,
        volume: float,
        entry_price: float,
        entry_time: datetime,
        exit_price: Optional[float] = None,
        exit_time: Optional[datetime] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        pnl: Optional[float] = None,
        commission: float = 0,
        slippage: float = 0,
        exit_reason: Optional[str] = None,
        strategy: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Log a trade to database.

        Args:
            trade_id: Unique trade identifier
            symbol: Trading symbol
            direction: 'buy' or 'sell'
            volume: Position size
            entry_price: Entry price
            entry_time: Entry timestamp
            exit_price: Exit price (if closed)
            exit_time: Exit timestamp (if closed)
            stop_loss: Stop loss price
            take_profit: Take profit price
            pnl: Profit/loss
            commission: Commission paid
            slippage: Slippage experienced
            exit_reason: Reason for exit
            strategy: Strategy name
            metadata: Additional data
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT OR REPLACE INTO trades (
                    trade_id, symbol, direction, volume, entry_price, exit_price,
                    stop_loss, take_profit, entry_time, exit_time, pnl, commission,
                    slippage, exit_reason, strategy, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_id, symbol, direction, volume, entry_price, exit_price,
                stop_loss, take_profit, entry_time.isoformat(),
                exit_time.isoformat() if exit_time else None,
                pnl, commission, slippage, exit_reason, strategy,
                json.dumps(metadata) if metadata else None
            ))

            conn.commit()
            logger.debug(f"Trade logged: {trade_id}")

        except Exception as e:
            logger.error(f"Failed to log trade: {e}")
            conn.rollback()
        finally:
            conn.close()

    def log_equity_snapshot(
        self,
        equity: float,
        open_positions: int = 0,
        unrealized_pnl: float = 0
    ) -> None:
        """Log current equity snapshot."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO equity_snapshots (timestamp, equity, open_positions, unrealized_pnl)
                VALUES (?, ?, ?, ?)
            """, (datetime.utcnow().isoformat(), equity, open_positions, unrealized_pnl))

            conn.commit()
        except Exception as e:
            logger.error(f"Failed to log equity: {e}")
        finally:
            conn.close()

    def log_daily_metrics(
        self,
        date_val: date,
        starting_equity: float,
        ending_equity: float,
        high_equity: float,
        low_equity: float,
        total_pnl: float,
        total_trades: int,
        winning_trades: int,
        losing_trades: int,
        total_commission: float,
        max_drawdown: float,
        sharpe_ratio: Optional[float] = None
    ) -> None:
        """Log daily performance metrics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT OR REPLACE INTO daily_metrics (
                    date, starting_equity, ending_equity, high_equity, low_equity,
                    total_pnl, total_trades, winning_trades, losing_trades,
                    total_commission, max_drawdown, sharpe_ratio
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                date_val.isoformat(), starting_equity, ending_equity, high_equity, low_equity,
                total_pnl, total_trades, winning_trades, losing_trades,
                total_commission, max_drawdown, sharpe_ratio
            ))

            conn.commit()
            logger.info(f"Daily metrics logged for {date_val}")

        except Exception as e:
            logger.error(f"Failed to log daily metrics: {e}")
        finally:
            conn.close()

    def get_trades(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        strategy: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Get trades from database.

        Args:
            symbol: Filter by symbol
            start_date: Start date filter
            end_date: End date filter
            strategy: Filter by strategy

        Returns:
            DataFrame of trades
        """
        conn = sqlite3.connect(self.db_path)

        query = "SELECT * FROM trades WHERE 1=1"
        params = []

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        if start_date:
            query += " AND entry_time >= ?"
            params.append(start_date.isoformat())

        if end_date:
            query += " AND entry_time <= ?"
            params.append(end_date.isoformat())

        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)

        query += " ORDER BY entry_time DESC"

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        return df

    def get_equity_curve(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Get equity curve data."""
        conn = sqlite3.connect(self.db_path)

        query = "SELECT timestamp, equity FROM equity_snapshots WHERE 1=1"
        params = []

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date.isoformat())

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date.isoformat())

        query += " ORDER BY timestamp"

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)

        return df

    def get_daily_metrics(
        self,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None
    ) -> pd.DataFrame:
        """Get daily metrics."""
        conn = sqlite3.connect(self.db_path)

        query = "SELECT * FROM daily_metrics WHERE 1=1"
        params = []

        if start_date:
            query += " AND date >= ?"
            params.append(start_date.isoformat())

        if end_date:
            query += " AND date <= ?"
            params.append(end_date.isoformat())

        query += " ORDER BY date DESC"

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        return df

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get overall performance summary."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Total trades
        cursor.execute("SELECT COUNT(*) FROM trades WHERE exit_time IS NOT NULL")
        total_trades = cursor.fetchone()[0]

        # Winning trades
        cursor.execute("SELECT COUNT(*) FROM trades WHERE pnl > 0")
        winning_trades = cursor.fetchone()[0]

        # Total PnL
        cursor.execute("SELECT COALESCE(SUM(pnl), 0) FROM trades")
        total_pnl = cursor.fetchone()[0]

        # Average PnL
        cursor.execute("SELECT COALESCE(AVG(pnl), 0) FROM trades WHERE exit_time IS NOT NULL")
        avg_pnl = cursor.fetchone()[0]

        # Best/Worst trade
        cursor.execute("SELECT COALESCE(MAX(pnl), 0) FROM trades")
        best_trade = cursor.fetchone()[0]

        cursor.execute("SELECT COALESCE(MIN(pnl), 0) FROM trades")
        worst_trade = cursor.fetchone()[0]

        # Total commission
        cursor.execute("SELECT COALESCE(SUM(commission), 0) FROM trades")
        total_commission = cursor.fetchone()[0]

        conn.close()

        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': total_trades - winning_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_pnl': avg_pnl,
            'best_trade': best_trade,
            'worst_trade': worst_trade,
            'total_commission': total_commission,
            'net_pnl': total_pnl - total_commission
        }

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate performance report.

        Args:
            output_path: Path to save report

        Returns:
            Report as string
        """
        summary = self.get_performance_summary()
        daily = self.get_daily_metrics()

        report_lines = [
            "=" * 60,
            "TRADING PERFORMANCE REPORT",
            f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "=" * 60,
            "",
            "OVERALL STATISTICS",
            "-" * 40,
            f"Total Trades:      {summary['total_trades']}",
            f"Winning Trades:    {summary['winning_trades']}",
            f"Losing Trades:     {summary['losing_trades']}",
            f"Win Rate:          {summary['win_rate']:.1f}%",
            "",
            f"Total PnL:         ${summary['total_pnl']:,.2f}",
            f"Net PnL:           ${summary['net_pnl']:,.2f}",
            f"Average PnL:       ${summary['avg_pnl']:.2f}",
            f"Best Trade:        ${summary['best_trade']:.2f}",
            f"Worst Trade:       ${summary['worst_trade']:.2f}",
            f"Total Commission:  ${summary['total_commission']:.2f}",
            "",
        ]

        if not daily.empty:
            report_lines.extend([
                "RECENT DAILY PERFORMANCE",
                "-" * 40,
            ])
            for _, row in daily.head(10).iterrows():
                report_lines.append(
                    f"{row['date']}: PnL ${row['total_pnl']:+.2f}, "
                    f"Trades: {row['total_trades']}, "
                    f"Win Rate: {(row['winning_trades']/row['total_trades']*100) if row['total_trades'] > 0 else 0:.0f}%"
                )

        report = "\n".join(report_lines)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")

        return report
