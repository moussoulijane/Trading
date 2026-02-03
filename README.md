# AlgoTrading Pro

**Production-Grade Algorithmic Trading System**

A comprehensive algorithmic trading system built for EUR/USD and GOLD (XAU/USD) trading on the XM broker platform. Designed with institutional-quality architecture for systematic trading.

## Features

- **Data Pipeline**: Robust data collection, cleaning, and feature engineering
- **Backtesting Framework**: Realistic transaction costs, slippage simulation, walk-forward optimization
- **Multiple Strategies**: Mean Reversion, Trend Following, ML-based (XGBoost, Ensemble)
- **Risk Management**: Kelly criterion, fixed fractional sizing, daily loss limits
- **MT5 Integration**: Live trading execution via MetaTrader 5
- **Monitoring Dashboard**: Streamlit-based real-time monitoring with Telegram alerts

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Trading

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` with your credentials:
```
MT5_LOGIN=your_account_number
MT5_PASSWORD=your_password
MT5_SERVER=XM-Real
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

### Running Backtests

```bash
# Mean Reversion strategy backtest
python main.py backtest --symbol EURUSD --strategy mean_reversion --days 365

# Trend Following strategy
python main.py backtest --symbol EURUSD --strategy trend_following --days 365

# ML-based strategy (XGBoost)
python main.py backtest --symbol EURUSD --strategy ml_xgboost --days 365
```

### Strategy Optimization

```bash
# Grid search optimization
python main.py optimize --symbol EURUSD --strategy mean_reversion --days 730

# Walk-forward optimization
python main.py walkforward --symbol EURUSD --days 730
```

### Monitoring Dashboard

```bash
# Generate and launch dashboard
python main.py dashboard
streamlit run dashboard_app.py
```

## Project Structure

```
Trading/
├── config/
│   └── config.yaml          # System configuration
├── data/
│   ├── raw/                  # Raw data files
│   ├── processed/            # Processed data
│   └── cache/                # Data cache
├── logs/                     # Application logs
├── models/                   # Saved ML models
├── notebooks/                # Jupyter notebooks
├── src/
│   ├── data/
│   │   ├── pipeline.py       # Data collection & cleaning
│   │   ├── indicators.py     # Technical indicators
│   │   ├── features.py       # Feature engineering
│   │   └── labels.py         # Label generation
│   ├── backtesting/
│   │   ├── engine.py         # Backtest engine
│   │   ├── metrics.py        # Performance metrics
│   │   └── optimizer.py      # Strategy optimization
│   ├── strategies/
│   │   ├── base.py           # Base strategy class
│   │   ├── baseline.py       # Mean Reversion, Trend Following
│   │   └── ml_strategies.py  # XGBoost, Ensemble strategies
│   ├── risk/
│   │   ├── manager.py        # Risk management
│   │   └── sizing.py         # Position sizing
│   ├── execution/
│   │   ├── engine.py         # MT5 execution
│   │   └── orders.py         # Order management
│   └── monitoring/
│       ├── dashboard.py      # Streamlit dashboard
│       ├── alerts.py         # Alert system
│       └── logger.py         # Trade logging
├── tests/
│   └── unit/                 # Unit tests
├── main.py                   # Main entry point
├── requirements.txt          # Dependencies
└── README.md
```

## Strategies

### Mean Reversion (Baseline)
- **Entry**: RSI oversold (<30) + price below Bollinger Band lower
- **Exit**: RSI > 50 or price above Bollinger Band middle
- **Stop Loss**: 2 × ATR
- **Take Profit**: 2:1 risk-reward ratio

### Trend Following (Baseline)
- **Entry**: EMA crossover (10/50) + ADX > 25
- **Exit**: Opposite EMA crossover or trailing stop
- **Stop Loss**: Trailing stop based on ATR

### XGBoost ML Strategy
- **Features**: 50+ technical indicators, time features, price action
- **Model**: XGBoost classifier (BUY/SELL/HOLD)
- **Probability threshold**: 60% confidence minimum
- **Walk-forward validation**: Prevents overfitting

### Ensemble Strategy
- **Models**: XGBoost + Random Forest + LightGBM
- **Voting**: Soft voting (probability averaging)
- **Robustness**: Multiple model agreement required

## Risk Management

- **Max risk per trade**: 1% of capital
- **Max daily loss**: 3% daily stop
- **Max positions**: 2 concurrent
- **Position sizing**: Fixed fractional or Kelly criterion

## Performance Metrics

The system calculates comprehensive metrics:

- **Returns**: Total return, CAGR, monthly returns
- **Risk**: Sharpe ratio, Sortino ratio, Calmar ratio, Max drawdown
- **Trades**: Win rate, Profit factor, Expectancy, Risk-reward ratio
- **Statistics**: t-test significance, autocorrelation, Monte Carlo simulation

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

## Configuration

Edit `config/config.yaml` to customize:

```yaml
# Risk settings
risk:
  max_risk_per_trade: 0.01
  max_daily_loss: 0.03
  max_positions: 2

# ML settings
ml:
  xgboost:
    n_estimators: 200
    max_depth: 5
    learning_rate: 0.01

# Backtesting
backtesting:
  initial_capital: 1000
  spread_pips: 0.8
```

## Best Practices

1. **Never trade without backtesting** - Always validate strategies on historical data
2. **Use walk-forward optimization** - Prevents overfitting
3. **Include realistic costs** - Spread, slippage, commission
4. **Risk management first** - Never risk more than 1-2% per trade
5. **Paper trade before live** - Test in demo environment first

## Disclaimer

This software is for educational purposes only. Trading forex and CFDs involves significant risk of loss. Past performance does not guarantee future results. Always trade responsibly.

## Author

**MOUSSAAB** - Senior Data Scientist

## License

MIT License
