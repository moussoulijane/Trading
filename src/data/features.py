"""
Feature Engineering Module
==========================

Comprehensive feature engineering for ML-based trading strategies.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from .indicators import TechnicalIndicators
from ..utils.config import get_config


class FeatureEngineer:
    """
    Feature engineering class for trading data.

    Creates features including:
    - Technical indicators
    - Time-based features
    - Price action features
    - Statistical features
    - Lag features
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize feature engineer.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}

        # Load from config file if not provided
        if not self.config:
            self.config = {
                'ema_periods': get_config('features.technical_indicators.ema_periods', [10, 20, 50, 200]),
                'rsi_periods': get_config('features.technical_indicators.rsi_periods', [14, 21]),
                'atr_period': get_config('features.technical_indicators.atr_period', 14),
                'bb_period': get_config('features.technical_indicators.bb_period', 20),
                'bb_std': get_config('features.technical_indicators.bb_std', 2.0),
                'macd_fast': get_config('features.technical_indicators.macd_fast', 12),
                'macd_slow': get_config('features.technical_indicators.macd_slow', 26),
                'macd_signal': get_config('features.technical_indicators.macd_signal', 9),
                'adx_period': get_config('features.technical_indicators.adx_period', 14),
                'stoch_k': get_config('features.technical_indicators.stoch_k', 14),
                'stoch_d': get_config('features.technical_indicators.stoch_d', 3),
            }

        self.ti = TechnicalIndicators()
        self.feature_names: List[str] = []

    def create_all_features(
        self,
        df: pd.DataFrame,
        include_time: bool = True,
        include_patterns: bool = True,
        include_lags: bool = True,
        drop_na: bool = True
    ) -> pd.DataFrame:
        """
        Create all features for ML model.

        Args:
            df: OHLCV DataFrame
            include_time: Include time-based features
            include_patterns: Include candlestick patterns
            include_lags: Include lag features
            drop_na: Drop rows with NaN values

        Returns:
            DataFrame with all features
        """
        logger.info(f"Creating features for {len(df)} rows")

        df = df.copy()

        # Technical indicators
        df = self._add_trend_indicators(df)
        df = self._add_momentum_indicators(df)
        df = self._add_volatility_indicators(df)
        df = self._add_volume_indicators(df)

        # Time features
        if include_time:
            df = self._add_time_features(df)

        # Price action features
        df = self._add_price_action_features(df)

        # Candlestick patterns
        if include_patterns:
            df = self._add_pattern_features(df)

        # Statistical features
        df = self._add_statistical_features(df)

        # Lag features
        if include_lags:
            df = self._add_lag_features(df)

        # Store feature names (excluding OHLCV and target)
        base_cols = ['open', 'high', 'low', 'close', 'volume']
        self.feature_names = [c for c in df.columns if c not in base_cols]

        # Drop NaN rows
        if drop_na:
            original_len = len(df)
            df = df.dropna()
            logger.info(f"Dropped {original_len - len(df)} rows with NaN values")

        logger.info(f"Created {len(self.feature_names)} features")
        return df

    def _add_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend indicators."""
        close = df['close']

        # EMAs
        for period in self.config['ema_periods']:
            df[f'ema_{period}'] = self.ti.ema(close, period)

        # EMA crossovers
        df['ema_10_20_cross'] = (df['ema_10'] > df['ema_20']).astype(int)
        df['ema_20_50_cross'] = (df['ema_20'] > df['ema_50']).astype(int)

        # Price position relative to EMAs
        for period in self.config['ema_periods']:
            df[f'price_above_ema_{period}'] = (close > df[f'ema_{period}']).astype(int)
            df[f'price_dist_ema_{period}'] = (close - df[f'ema_{period}']) / df[f'ema_{period}']

        # MACD
        macd, signal, hist = self.ti.macd(
            close,
            self.config['macd_fast'],
            self.config['macd_slow'],
            self.config['macd_signal']
        )
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist
        df['macd_cross'] = (macd > signal).astype(int)

        # ADX
        adx, plus_di, minus_di = self.ti.adx(
            df['high'], df['low'], df['close'],
            self.config['adx_period']
        )
        df['adx'] = adx
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di
        df['adx_strong_trend'] = (adx > 25).astype(int)
        df['di_cross'] = (plus_di > minus_di).astype(int)

        return df

    def _add_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum indicators."""
        close = df['close']
        high = df['high']
        low = df['low']

        # RSI
        for period in self.config['rsi_periods']:
            rsi = self.ti.rsi(close, period)
            df[f'rsi_{period}'] = rsi
            df[f'rsi_{period}_oversold'] = (rsi < 30).astype(int)
            df[f'rsi_{period}_overbought'] = (rsi > 70).astype(int)

        # Stochastic
        stoch_k, stoch_d = self.ti.stochastic(
            high, low, close,
            self.config['stoch_k'],
            self.config['stoch_d']
        )
        df['stoch_k'] = stoch_k
        df['stoch_d'] = stoch_d
        df['stoch_cross'] = (stoch_k > stoch_d).astype(int)
        df['stoch_oversold'] = (stoch_k < 20).astype(int)
        df['stoch_overbought'] = (stoch_k > 80).astype(int)

        # Williams %R
        df['williams_r'] = self.ti.williams_r(high, low, close, 14)

        # ROC
        df['roc_10'] = self.ti.roc(close, 10)
        df['roc_20'] = self.ti.roc(close, 20)

        # Momentum
        df['momentum_10'] = self.ti.momentum(close, 10)

        # CCI
        df['cci'] = self.ti.cci(high, low, close, 20)

        return df

    def _add_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility indicators."""
        close = df['close']
        high = df['high']
        low = df['low']

        # ATR
        atr = self.ti.atr(high, low, close, self.config['atr_period'])
        df['atr'] = atr
        df['atr_pct'] = atr / close  # ATR as percentage of price

        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.ti.bollinger_bands(
            close,
            self.config['bb_period'],
            self.config['bb_std']
        )
        df['bb_upper'] = bb_upper
        df['bb_middle'] = bb_middle
        df['bb_lower'] = bb_lower
        df['bb_width'] = (bb_upper - bb_lower) / bb_middle
        df['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
        df['price_above_bb_upper'] = (close > bb_upper).astype(int)
        df['price_below_bb_lower'] = (close < bb_lower).astype(int)

        # Keltner Channels
        kc_upper, kc_middle, kc_lower = self.ti.keltner_channels(high, low, close)
        df['kc_upper'] = kc_upper
        df['kc_middle'] = kc_middle
        df['kc_lower'] = kc_lower

        # Squeeze indicator (BB inside KC)
        df['squeeze'] = ((bb_lower > kc_lower) & (bb_upper < kc_upper)).astype(int)

        # Historical volatility
        df['volatility_10'] = close.pct_change().rolling(10).std() * np.sqrt(252)
        df['volatility_20'] = close.pct_change().rolling(20).std() * np.sqrt(252)

        return df

    def _add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume indicators."""
        if 'volume' not in df.columns:
            return df

        volume = df['volume']
        close = df['close']

        # Volume moving averages
        df['volume_sma_10'] = self.ti.sma(volume, 10)
        df['volume_sma_20'] = self.ti.sma(volume, 20)

        # Volume ratio
        df['volume_ratio'] = volume / df['volume_sma_20']

        # OBV
        df['obv'] = self.ti.obv(close, volume)
        df['obv_sma'] = self.ti.sma(df['obv'], 20)

        # MFI
        df['mfi'] = self.ti.mfi(df['high'], df['low'], close, volume, 14)

        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        if df.index.tz is None:
            idx = df.index.tz_localize('UTC')
        else:
            idx = df.index

        # Basic time features
        df['hour'] = idx.hour
        df['day_of_week'] = idx.dayofweek
        df['day_of_month'] = idx.day
        df['month'] = idx.month
        df['is_month_start'] = idx.is_month_start.astype(int)
        df['is_month_end'] = idx.is_month_end.astype(int)

        # Trading sessions
        hour = idx.hour

        # Asian session (Tokyo): 00:00 - 08:00 UTC
        df['is_asian_session'] = ((hour >= 0) & (hour < 8)).astype(int)

        # London session: 08:00 - 16:00 UTC
        df['is_london_session'] = ((hour >= 8) & (hour < 16)).astype(int)

        # New York session: 13:00 - 21:00 UTC
        df['is_ny_session'] = ((hour >= 13) & (hour < 21)).astype(int)

        # Session overlaps
        df['is_london_ny_overlap'] = ((hour >= 13) & (hour < 16)).astype(int)

        # Weekend proximity
        df['is_friday'] = (idx.dayofweek == 4).astype(int)
        df['is_monday'] = (idx.dayofweek == 0).astype(int)

        return df

    def _add_price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price action features."""
        open_ = df['open']
        high = df['high']
        low = df['low']
        close = df['close']

        # Candle body and shadows
        df['body'] = close - open_
        df['body_pct'] = df['body'] / open_
        df['upper_shadow'] = high - np.maximum(open_, close)
        df['lower_shadow'] = np.minimum(open_, close) - low
        df['candle_range'] = high - low
        df['body_to_range'] = df['body'].abs() / (df['candle_range'] + 1e-10)

        # Returns at various horizons
        df['return_1'] = close.pct_change(1)
        df['return_2'] = close.pct_change(2)
        df['return_5'] = close.pct_change(5)
        df['return_10'] = close.pct_change(10)
        df['return_20'] = close.pct_change(20)

        # High/Low relative to recent range
        df['high_5d'] = high.rolling(5).max()
        df['low_5d'] = low.rolling(5).min()
        df['high_10d'] = high.rolling(10).max()
        df['low_10d'] = low.rolling(10).min()
        df['high_20d'] = high.rolling(20).max()
        df['low_20d'] = low.rolling(20).min()

        # Position in range
        df['position_in_5d_range'] = (close - df['low_5d']) / (df['high_5d'] - df['low_5d'] + 1e-10)
        df['position_in_10d_range'] = (close - df['low_10d']) / (df['high_10d'] - df['low_10d'] + 1e-10)
        df['position_in_20d_range'] = (close - df['low_20d']) / (df['high_20d'] - df['low_20d'] + 1e-10)

        # Gap detection
        df['gap'] = open_ - close.shift(1)
        df['gap_pct'] = df['gap'] / close.shift(1)

        return df

    def _add_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern features."""
        patterns = self.ti.detect_candlestick_patterns(
            df['open'], df['high'], df['low'], df['close']
        )

        for col in patterns.columns:
            df[f'pattern_{col}'] = patterns[col]

        return df

    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add statistical features."""
        close = df['close']
        returns = close.pct_change()

        # Rolling statistics on returns
        for window in [10, 20]:
            df[f'return_mean_{window}'] = returns.rolling(window).mean()
            df[f'return_std_{window}'] = returns.rolling(window).std()
            df[f'return_skew_{window}'] = returns.rolling(window).skew()
            df[f'return_kurt_{window}'] = returns.rolling(window).kurt()

        # Z-score of price
        df['price_zscore_20'] = (close - close.rolling(20).mean()) / (close.rolling(20).std() + 1e-10)
        df['price_zscore_50'] = (close - close.rolling(50).mean()) / (close.rolling(50).std() + 1e-10)

        # Consecutive up/down days
        direction = np.sign(returns)
        df['consecutive_up'] = direction.groupby((direction != direction.shift()).cumsum()).cumcount() + 1
        df['consecutive_up'] = df['consecutive_up'] * direction
        df['consecutive_up'] = df['consecutive_up'].clip(lower=-10, upper=10)

        return df

    def _add_lag_features(
        self,
        df: pd.DataFrame,
        lags: List[int] = [1, 2, 3, 5]
    ) -> pd.DataFrame:
        """Add lagged versions of key features."""
        key_features = [
            'return_1', 'rsi_14', 'macd_hist', 'atr_pct',
            'bb_position', 'volume_ratio'
        ]

        for feature in key_features:
            if feature in df.columns:
                for lag in lags:
                    df[f'{feature}_lag{lag}'] = df[feature].shift(lag)

        return df

    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names.

        Returns:
            List of feature column names
        """
        return self.feature_names

    def select_top_features(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        n_features: int = 20
    ) -> List[str]:
        """
        Select top N features based on importance.

        Uses XGBoost feature importance for selection.

        Args:
            df: Feature DataFrame
            target: Target variable
            n_features: Number of features to select

        Returns:
            List of top feature names
        """
        try:
            from xgboost import XGBClassifier
        except ImportError:
            logger.warning("XGBoost not available, returning all features")
            return self.feature_names[:n_features]

        # Prepare data
        X = df[self.feature_names].dropna()
        y = target.loc[X.index]

        # Quick model for feature importance
        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X, y)

        # Get feature importance
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        top_features = importance.head(n_features)['feature'].tolist()

        logger.info(f"Selected top {n_features} features")
        return top_features
