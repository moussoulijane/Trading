"""
Trading Dashboard Module
========================

Streamlit-based monitoring dashboard.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import pandas as pd
from loguru import logger


class TradingDashboard:
    """
    Trading dashboard for monitoring and analysis.

    Can be run as a Streamlit app or used programmatically.
    """

    def __init__(self, trade_logger: Optional["TradeLogger"] = None):
        """
        Initialize dashboard.

        Args:
            trade_logger: TradeLogger instance for data access
        """
        self.trade_logger = trade_logger

    def create_streamlit_app(self):
        """
        Create and return Streamlit app code.

        Returns:
            String containing Streamlit app code
        """
        app_code = '''
"""
AlgoTrading Pro Dashboard
=========================

Run with: streamlit run dashboard_app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
sys.path.insert(0, '.')

from src.monitoring.logger import TradeLogger

# Page config
st.set_page_config(
    page_title="AlgoTrading Pro Dashboard",
    page_icon="📈",
    layout="wide"
)

# Initialize logger
@st.cache_resource
def get_logger():
    return TradeLogger()

logger = get_logger()

# Title
st.title("📈 AlgoTrading Pro Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.header("Filters")
date_range = st.sidebar.selectbox(
    "Date Range",
    ["Last 7 Days", "Last 30 Days", "Last 90 Days", "All Time"]
)

# Calculate date filter
if date_range == "Last 7 Days":
    start_date = datetime.utcnow() - timedelta(days=7)
elif date_range == "Last 30 Days":
    start_date = datetime.utcnow() - timedelta(days=30)
elif date_range == "Last 90 Days":
    start_date = datetime.utcnow() - timedelta(days=90)
else:
    start_date = None

# Get data
summary = logger.get_performance_summary()
trades = logger.get_trades(start_date=start_date)
equity_df = logger.get_equity_curve(start_date=start_date)

# Key Metrics Row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total PnL",
        f"${summary['total_pnl']:,.2f}",
        delta=f"{summary['avg_pnl']:.2f} avg"
    )

with col2:
    st.metric(
        "Win Rate",
        f"{summary['win_rate']:.1f}%",
        delta=f"{summary['winning_trades']}/{summary['total_trades']} trades"
    )

with col3:
    st.metric(
        "Total Trades",
        summary['total_trades']
    )

with col4:
    st.metric(
        "Net PnL",
        f"${summary['net_pnl']:,.2f}"
    )

st.markdown("---")

# Charts Row
col1, col2 = st.columns(2)

with col1:
    st.subheader("Equity Curve")
    if not equity_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=equity_df.index,
            y=equity_df['equity'],
            mode='lines',
            name='Equity',
            line=dict(color='#00CC96')
        ))
        fig.update_layout(
            height=400,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_title="Date",
            yaxis_title="Equity ($)"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No equity data available")

with col2:
    st.subheader("PnL Distribution")
    if not trades.empty and 'pnl' in trades.columns:
        pnl_data = trades['pnl'].dropna()
        if len(pnl_data) > 0:
            fig = px.histogram(
                pnl_data,
                nbins=30,
                title="Trade PnL Distribution"
            )
            fig.update_layout(
                height=400,
                margin=dict(l=0, r=0, t=30, b=0),
                xaxis_title="PnL ($)",
                yaxis_title="Count"
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No trade data available")

st.markdown("---")

# Recent Trades
st.subheader("Recent Trades")
if not trades.empty:
    display_cols = ['trade_id', 'symbol', 'direction', 'volume', 'entry_price',
                    'exit_price', 'pnl', 'entry_time', 'exit_reason']
    display_cols = [c for c in display_cols if c in trades.columns]

    st.dataframe(
        trades[display_cols].head(20),
        use_container_width=True
    )
else:
    st.info("No trades recorded yet")

# Performance by Symbol
st.markdown("---")
st.subheader("Performance by Symbol")

if not trades.empty and 'symbol' in trades.columns and 'pnl' in trades.columns:
    symbol_perf = trades.groupby('symbol').agg({
        'pnl': ['sum', 'count', 'mean']
    }).round(2)
    symbol_perf.columns = ['Total PnL', 'Trades', 'Avg PnL']
    symbol_perf = symbol_perf.sort_values('Total PnL', ascending=False)

    st.dataframe(symbol_perf, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    f"*Last updated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}*"
)
'''
        return app_code

    def save_dashboard_app(self, output_path: str = "dashboard_app.py") -> str:
        """
        Save Streamlit dashboard app to file.

        Args:
            output_path: Output file path

        Returns:
            Path to saved file
        """
        app_code = self.create_streamlit_app()

        with open(output_path, 'w') as f:
            f.write(app_code)

        logger.info(f"Dashboard app saved to {output_path}")
        logger.info(f"Run with: streamlit run {output_path}")

        return output_path

    def get_live_metrics(self) -> Dict[str, Any]:
        """
        Get current live trading metrics.

        Returns:
            Dictionary with live metrics
        """
        if self.trade_logger is None:
            return {}

        summary = self.trade_logger.get_performance_summary()
        equity = self.trade_logger.get_equity_curve()

        # Calculate additional metrics
        if not equity.empty:
            current_equity = equity['equity'].iloc[-1]
            peak_equity = equity['equity'].max()
            drawdown = (peak_equity - current_equity) / peak_equity * 100 if peak_equity > 0 else 0
        else:
            current_equity = 0
            drawdown = 0

        return {
            **summary,
            'current_equity': current_equity,
            'current_drawdown_pct': drawdown,
            'last_updated': datetime.utcnow().isoformat()
        }

    def format_metrics_text(self, metrics: Dict[str, Any]) -> str:
        """
        Format metrics as text for console display.

        Args:
            metrics: Metrics dictionary

        Returns:
            Formatted text string
        """
        lines = [
            "=" * 50,
            "LIVE TRADING METRICS",
            "=" * 50,
            f"Total Trades:     {metrics.get('total_trades', 0)}",
            f"Win Rate:         {metrics.get('win_rate', 0):.1f}%",
            f"Total PnL:        ${metrics.get('total_pnl', 0):,.2f}",
            f"Current Equity:   ${metrics.get('current_equity', 0):,.2f}",
            f"Current Drawdown: {metrics.get('current_drawdown_pct', 0):.1f}%",
            "-" * 50,
            f"Updated: {metrics.get('last_updated', 'N/A')}",
            "=" * 50,
        ]

        return "\n".join(lines)
