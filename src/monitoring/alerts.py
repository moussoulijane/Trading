"""
Alert Manager Module
====================

Trading alerts via Telegram, email, and other channels.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class Alert:
    """Represents an alert."""
    type: str  # 'INFO', 'WARNING', 'CRITICAL'
    title: str
    message: str
    timestamp: datetime
    data: Optional[Dict] = None


class AlertChannel(ABC):
    """Base class for alert channels."""

    @abstractmethod
    def send(self, alert: Alert) -> bool:
        """Send alert through this channel."""
        pass


class TelegramChannel(AlertChannel):
    """Telegram alert channel."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None
    ):
        """
        Initialize Telegram channel.

        Args:
            bot_token: Telegram bot token
            chat_id: Telegram chat ID
        """
        self.bot_token = bot_token or os.getenv('TELEGRAM_BOT_TOKEN')
        self.chat_id = chat_id or os.getenv('TELEGRAM_CHAT_ID')
        self.enabled = bool(self.bot_token and self.chat_id)

        if not self.enabled:
            logger.warning("Telegram alerts disabled - missing credentials")

    def send(self, alert: Alert) -> bool:
        """Send alert via Telegram."""
        if not self.enabled:
            return False

        try:
            import requests

            # Format message
            emoji_map = {
                'INFO': 'ℹ️',
                'WARNING': '⚠️',
                'CRITICAL': '🚨',
                'TRADE': '💹',
                'PROFIT': '💰',
                'LOSS': '📉'
            }

            emoji = emoji_map.get(alert.type, '📢')
            text = f"{emoji} *{alert.title}*\n\n{alert.message}"

            if alert.data:
                text += "\n\n*Details:*"
                for key, value in alert.data.items():
                    text += f"\n• {key}: `{value}`"

            text += f"\n\n_{alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}_"

            # Send message
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': 'Markdown'
            }

            response = requests.post(url, json=payload, timeout=10)

            if response.status_code == 200:
                logger.debug(f"Telegram alert sent: {alert.title}")
                return True
            else:
                logger.error(f"Telegram send failed: {response.text}")
                return False

        except Exception as e:
            logger.error(f"Telegram error: {e}")
            return False


class EmailChannel(AlertChannel):
    """Email alert channel."""

    def __init__(
        self,
        smtp_server: Optional[str] = None,
        smtp_port: int = 587,
        username: Optional[str] = None,
        password: Optional[str] = None,
        recipient: Optional[str] = None
    ):
        """
        Initialize Email channel.

        Args:
            smtp_server: SMTP server address
            smtp_port: SMTP port
            username: SMTP username
            password: SMTP password
            recipient: Recipient email
        """
        self.smtp_server = smtp_server or os.getenv('SMTP_SERVER')
        self.smtp_port = smtp_port
        self.username = username or os.getenv('SMTP_USER')
        self.password = password or os.getenv('SMTP_PASSWORD')
        self.recipient = recipient or os.getenv('ALERT_EMAIL')
        self.enabled = bool(self.smtp_server and self.username and self.password and self.recipient)

        if not self.enabled:
            logger.warning("Email alerts disabled - missing credentials")

    def send(self, alert: Alert) -> bool:
        """Send alert via email."""
        if not self.enabled:
            return False

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.username
            msg['To'] = self.recipient
            msg['Subject'] = f"[{alert.type}] Trading Alert: {alert.title}"

            # Body
            body = f"""
Trading System Alert
====================

Type: {alert.type}
Title: {alert.title}
Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}

Message:
{alert.message}
"""

            if alert.data:
                body += "\nDetails:\n"
                for key, value in alert.data.items():
                    body += f"  - {key}: {value}\n"

            msg.attach(MIMEText(body, 'plain'))

            # Send
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.send_message(msg)

            logger.debug(f"Email alert sent: {alert.title}")
            return True

        except Exception as e:
            logger.error(f"Email error: {e}")
            return False


class ConsoleChannel(AlertChannel):
    """Console logging channel (always enabled)."""

    def send(self, alert: Alert) -> bool:
        """Log alert to console."""
        log_methods = {
            'INFO': logger.info,
            'WARNING': logger.warning,
            'CRITICAL': logger.error,
            'TRADE': logger.info,
            'PROFIT': logger.info,
            'LOSS': logger.warning
        }

        log_method = log_methods.get(alert.type, logger.info)
        log_method(f"[{alert.type}] {alert.title}: {alert.message}")

        return True


class AlertManager:
    """
    Central alert management system.

    Handles:
    - Multiple alert channels
    - Alert filtering by type
    - Rate limiting
    - Alert history
    """

    def __init__(self, enable_telegram: bool = True, enable_email: bool = False):
        """
        Initialize Alert Manager.

        Args:
            enable_telegram: Enable Telegram alerts
            enable_email: Enable email alerts
        """
        self.channels: List[AlertChannel] = [ConsoleChannel()]

        if enable_telegram:
            telegram = TelegramChannel()
            if telegram.enabled:
                self.channels.append(telegram)

        if enable_email:
            email = EmailChannel()
            if email.enabled:
                self.channels.append(email)

        self.alert_history: List[Alert] = []
        self._last_alert_times: Dict[str, datetime] = {}
        self._rate_limit_seconds = 60  # Minimum seconds between same alerts

        logger.info(f"AlertManager initialized with {len(self.channels)} channels")

    def send_alert(
        self,
        alert_type: str,
        title: str,
        message: str,
        data: Optional[Dict] = None,
        rate_limit: bool = True
    ) -> bool:
        """
        Send an alert.

        Args:
            alert_type: Type of alert
            title: Alert title
            message: Alert message
            data: Additional data
            rate_limit: Apply rate limiting

        Returns:
            True if alert was sent
        """
        # Rate limiting
        if rate_limit:
            alert_key = f"{alert_type}:{title}"
            last_time = self._last_alert_times.get(alert_key)

            if last_time:
                elapsed = (datetime.utcnow() - last_time).total_seconds()
                if elapsed < self._rate_limit_seconds:
                    logger.debug(f"Alert rate-limited: {title}")
                    return False

            self._last_alert_times[alert_key] = datetime.utcnow()

        # Create alert
        alert = Alert(
            type=alert_type,
            title=title,
            message=message,
            timestamp=datetime.utcnow(),
            data=data
        )

        # Store in history
        self.alert_history.append(alert)
        if len(self.alert_history) > 1000:
            self.alert_history = self.alert_history[-500:]

        # Send through all channels
        success = False
        for channel in self.channels:
            if channel.send(alert):
                success = True

        return success

    # Convenience methods
    def info(self, title: str, message: str, data: Optional[Dict] = None) -> bool:
        """Send info alert."""
        return self.send_alert('INFO', title, message, data)

    def warning(self, title: str, message: str, data: Optional[Dict] = None) -> bool:
        """Send warning alert."""
        return self.send_alert('WARNING', title, message, data)

    def critical(self, title: str, message: str, data: Optional[Dict] = None) -> bool:
        """Send critical alert."""
        return self.send_alert('CRITICAL', title, message, data, rate_limit=False)

    def trade_opened(
        self,
        symbol: str,
        direction: str,
        volume: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> bool:
        """Send trade opened alert."""
        return self.send_alert(
            'TRADE',
            f'Trade Opened: {direction.upper()} {symbol}',
            f'Opened {direction.upper()} position on {symbol}',
            {
                'Symbol': symbol,
                'Direction': direction.upper(),
                'Volume': f'{volume:.2f} lots',
                'Entry': f'{price:.5f}',
                'Stop Loss': f'{stop_loss:.5f}' if stop_loss else 'None',
                'Take Profit': f'{take_profit:.5f}' if take_profit else 'None'
            }
        )

    def trade_closed(
        self,
        symbol: str,
        direction: str,
        pnl: float,
        exit_reason: str
    ) -> bool:
        """Send trade closed alert."""
        alert_type = 'PROFIT' if pnl > 0 else 'LOSS'
        pnl_emoji = '💰' if pnl > 0 else '📉'

        return self.send_alert(
            alert_type,
            f'Trade Closed: {symbol} {pnl_emoji}',
            f'Closed {direction.upper()} position on {symbol}',
            {
                'Symbol': symbol,
                'PnL': f'${pnl:+.2f}',
                'Reason': exit_reason
            }
        )

    def daily_summary(
        self,
        total_trades: int,
        winning_trades: int,
        total_pnl: float,
        current_equity: float
    ) -> bool:
        """Send daily summary alert."""
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        return self.send_alert(
            'INFO',
            'Daily Trading Summary',
            'End of day summary for your trading system',
            {
                'Total Trades': total_trades,
                'Winning Trades': winning_trades,
                'Win Rate': f'{win_rate:.1f}%',
                'Total PnL': f'${total_pnl:+.2f}',
                'Current Equity': f'${current_equity:,.2f}'
            },
            rate_limit=False
        )

    def performance_warning(
        self,
        metric: str,
        current_value: float,
        threshold: float,
        message: str
    ) -> bool:
        """Send performance warning alert."""
        return self.send_alert(
            'WARNING',
            f'Performance Warning: {metric}',
            message,
            {
                'Metric': metric,
                'Current Value': f'{current_value:.2f}',
                'Threshold': f'{threshold:.2f}'
            }
        )

    def system_error(self, error_type: str, error_message: str) -> bool:
        """Send system error alert."""
        return self.send_alert(
            'CRITICAL',
            f'System Error: {error_type}',
            error_message,
            rate_limit=False
        )
