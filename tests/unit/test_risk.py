"""
Unit tests for Risk Management module.
"""

import pytest
from datetime import datetime, date

from src.risk.manager import RiskManager, RiskLimits, TradeValidation
from src.risk.sizing import PositionSizer, DynamicSizer


class TestRiskManager:
    """Test suite for RiskManager class."""

    @pytest.fixture
    def risk_manager(self):
        """Create RiskManager instance."""
        limits = RiskLimits(
            max_risk_per_trade=0.01,
            max_daily_loss=0.03,
            max_positions=2,
            min_account_balance=100
        )
        return RiskManager(initial_capital=10000, limits=limits)

    def test_init(self, risk_manager):
        """Test initialization."""
        assert risk_manager.initial_capital == 10000
        assert risk_manager.current_capital == 10000
        assert risk_manager.limits.max_risk_per_trade == 0.01

    def test_validate_trade_valid(self, risk_manager):
        """Test validation of valid trade."""
        result = risk_manager.validate_trade(
            signal=1,
            symbol='EURUSD',
            entry_price=1.1000,
            stop_loss_price=1.0950
        )

        assert result.is_valid
        assert result.position_size > 0
        assert result.risk_amount > 0

    def test_validate_trade_max_positions(self, risk_manager):
        """Test validation when max positions reached."""
        # Add fake positions
        risk_manager.open_positions = [{'symbol': 'EURUSD'}, {'symbol': 'GBPUSD'}]

        result = risk_manager.validate_trade(
            signal=1,
            symbol='USDJPY',
            entry_price=110.00,
            stop_loss_price=109.50
        )

        assert not result.is_valid
        assert 'Maximum positions' in result.rejection_reason

    def test_validate_trade_insufficient_capital(self, risk_manager):
        """Test validation with insufficient capital."""
        risk_manager.current_capital = 50  # Below minimum

        result = risk_manager.validate_trade(
            signal=1,
            symbol='EURUSD',
            entry_price=1.1000,
            stop_loss_price=1.0950
        )

        assert not result.is_valid
        assert 'balance below minimum' in result.rejection_reason

    def test_record_trade_result(self, risk_manager):
        """Test recording trade results."""
        initial_capital = risk_manager.current_capital

        risk_manager.record_trade_result(
            symbol='EURUSD',
            pnl=100,
            entry_time=datetime.now(),
            exit_time=datetime.now()
        )

        assert risk_manager.current_capital == initial_capital + 100
        assert len(risk_manager.trade_history) == 1

    def test_daily_loss_limit(self, risk_manager):
        """Test daily loss limit enforcement."""
        # Record losing trades
        for _ in range(5):
            risk_manager.record_trade_result(
                symbol='EURUSD',
                pnl=-100,
                entry_time=datetime.now(),
                exit_time=datetime.now()
            )

        # Should be blocked after exceeding daily limit
        is_allowed, reason = risk_manager.is_trading_allowed()

        # If loss exceeds 3% of capital, trading should be blocked
        if risk_manager._today_pnl < -risk_manager.current_capital * 0.03:
            assert not is_allowed

    def test_calculate_kelly_size(self, risk_manager):
        """Test Kelly criterion calculation."""
        kelly = risk_manager.calculate_kelly_size(
            win_rate=0.55,
            avg_win=100,
            avg_loss=80,
            kelly_fraction=0.5
        )

        assert 0 <= kelly <= 0.25

    def test_get_risk_metrics(self, risk_manager):
        """Test risk metrics summary."""
        metrics = risk_manager.get_risk_metrics()

        assert 'current_capital' in metrics
        assert 'initial_capital' in metrics
        assert 'is_trading_allowed' in metrics


class TestPositionSizer:
    """Test suite for PositionSizer class."""

    @pytest.fixture
    def sizer(self):
        """Create PositionSizer instance."""
        return PositionSizer(
            method='fixed_fractional',
            base_risk_pct=0.01,
            min_size=0.01,
            max_size=10.0
        )

    def test_fixed_fractional(self, sizer):
        """Test fixed fractional sizing."""
        size = sizer.calculate_size(
            capital=10000,
            entry_price=1.1000,
            stop_loss_price=1.0950,
            pip_value=0.0001
        )

        assert sizer.min_size <= size <= sizer.max_size

    def test_minimum_size(self, sizer):
        """Test minimum size enforcement."""
        size = sizer.calculate_size(
            capital=100,  # Very small capital
            entry_price=1.1000,
            stop_loss_price=1.0999,  # Very tight stop
            pip_value=0.0001
        )

        assert size >= sizer.min_size

    def test_maximum_size(self, sizer):
        """Test maximum size enforcement."""
        sizer.max_size = 1.0

        size = sizer.calculate_size(
            capital=1000000,  # Very large capital
            entry_price=1.1000,
            stop_loss_price=1.0950,
            pip_value=0.0001
        )

        assert size <= sizer.max_size

    def test_add_trade_history(self, sizer):
        """Test trade history tracking."""
        sizer.add_trade(100)
        sizer.add_trade(-50)
        sizer.add_trade(75)

        stats = sizer.get_statistics()

        assert stats['total_trades'] == 3
        assert stats['win_rate'] == 2/3


class TestDynamicSizer:
    """Test suite for DynamicSizer class."""

    @pytest.fixture
    def dynamic_sizer(self):
        """Create DynamicSizer instance."""
        base = PositionSizer(base_risk_pct=0.01)
        return DynamicSizer(base, drawdown_reduction=True, streak_adjustment=True)

    def test_drawdown_reduction(self, dynamic_sizer):
        """Test position reduction during drawdown."""
        dynamic_sizer.peak_capital = 10000

        # Simulate 15% drawdown
        size_normal = dynamic_sizer.calculate_size(
            capital=10000,
            entry_price=1.1000,
            stop_loss_price=1.0950
        )

        size_drawdown = dynamic_sizer.calculate_size(
            capital=8500,  # 15% drawdown
            entry_price=1.1000,
            stop_loss_price=1.0950
        )

        # Size should be reduced during drawdown
        assert size_drawdown < size_normal

    def test_streak_adjustment(self, dynamic_sizer):
        """Test position adjustment based on streaks."""
        # Record losing streak
        for _ in range(5):
            dynamic_sizer.update(9000, -100)

        assert dynamic_sizer.consecutive_losses == 5
        assert dynamic_sizer.consecutive_wins == 0

        # Record winning trade
        dynamic_sizer.update(9100, 100)

        assert dynamic_sizer.consecutive_wins == 1
        assert dynamic_sizer.consecutive_losses == 0
