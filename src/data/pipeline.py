"""
Data Pipeline Module
====================

Comprehensive data pipeline for collecting, cleaning, and processing
financial market data for algorithmic trading.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pickle

import numpy as np
import pandas as pd
from loguru import logger

from ..utils.config import get_config


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


class DataPipeline:
    """
    Production-grade data pipeline for trading data.

    Handles:
    - Historical data collection (MT5, CSV, alternative sources)
    - Data cleaning and validation
    - Caching for performance
    - Data integrity checks

    Attributes:
        cache_dir: Directory for cached data
        raw_dir: Directory for raw data files
        processed_dir: Directory for processed data
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        raw_dir: Optional[str] = None,
        processed_dir: Optional[str] = None
    ):
        """
        Initialize the data pipeline.

        Args:
            cache_dir: Cache directory path
            raw_dir: Raw data directory path
            processed_dir: Processed data directory path
        """
        base_path = Path(__file__).parent.parent.parent

        self.cache_dir = Path(cache_dir or get_config("data.cache_dir", "data/cache"))
        self.raw_dir = Path(raw_dir or get_config("data.raw_dir", "data/raw"))
        self.processed_dir = Path(processed_dir or get_config("data.processed_dir", "data/processed"))

        # Make paths absolute
        if not self.cache_dir.is_absolute():
            self.cache_dir = base_path / self.cache_dir
        if not self.raw_dir.is_absolute():
            self.raw_dir = base_path / self.raw_dir
        if not self.processed_dir.is_absolute():
            self.processed_dir = base_path / self.processed_dir

        # Create directories
        for dir_path in [self.cache_dir, self.raw_dir, self.processed_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        self.cache_expiry_hours = get_config("data.cache_expiry_hours", 24)

        logger.info(f"DataPipeline initialized - Cache: {self.cache_dir}")

    def collect_historical_data(
        self,
        symbol: str,
        timeframe: str,
        start_date: Union[str, datetime],
        end_date: Union[str, datetime, None] = None,
        source: str = "mt5"
    ) -> pd.DataFrame:
        """
        Collect historical OHLCV data.

        Args:
            symbol: Trading symbol (e.g., 'EURUSD')
            timeframe: Timeframe (M1, M5, M15, M30, H1, H4, D1)
            start_date: Start date for data collection
            end_date: End date (defaults to now)
            source: Data source ('mt5', 'csv', 'dukascopy')

        Returns:
            DataFrame with OHLCV data

        Raises:
            DataValidationError: If data validation fails
        """
        # Parse dates
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)
        elif end_date is None:
            end_date = datetime.utcnow()

        # Check cache first
        cache_key = f"{symbol}_{timeframe}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            logger.info(f"Loaded {symbol} {timeframe} data from cache")
            return cached_data

        # Collect based on source
        logger.info(f"Collecting {symbol} {timeframe} data from {source}")

        if source == "mt5":
            df = self._collect_from_mt5(symbol, timeframe, start_date, end_date)
        elif source == "csv":
            df = self._collect_from_csv(symbol, timeframe, start_date, end_date)
        else:
            raise ValueError(f"Unknown data source: {source}")

        # Validate data
        self._validate_ohlcv(df, symbol)

        # Cache the data
        self._save_to_cache(cache_key, df)

        logger.info(f"Collected {len(df)} rows for {symbol} {timeframe}")
        return df

    def _collect_from_mt5(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Collect data from MetaTrader 5.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string
            start_date: Start datetime
            end_date: End datetime

        Returns:
            DataFrame with OHLCV data
        """
        try:
            import MetaTrader5 as mt5
        except ImportError:
            logger.warning("MT5 not available, generating sample data for testing")
            return self._generate_sample_data(symbol, timeframe, start_date, end_date)

        # Map timeframe string to MT5 constant
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }

        if timeframe not in tf_map:
            raise ValueError(f"Invalid timeframe: {timeframe}")

        mt5_tf = tf_map[timeframe]

        # Initialize MT5
        if not mt5.initialize():
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            raise ConnectionError("Failed to connect to MT5")

        try:
            # Get data
            rates = mt5.copy_rates_range(symbol, mt5_tf, start_date, end_date)

            if rates is None or len(rates) == 0:
                raise DataValidationError(f"No data received for {symbol}")

            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.index = df.index.tz_localize('UTC')

            # Rename columns to standard format
            df = df.rename(columns={
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'tick_volume': 'volume',
                'spread': 'spread',
                'real_volume': 'real_volume'
            })

            # Keep only essential columns
            essential_cols = ['open', 'high', 'low', 'close', 'volume']
            df = df[[c for c in essential_cols if c in df.columns]]

            return df

        finally:
            mt5.shutdown()

    def _collect_from_csv(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string
            start_date: Start datetime
            end_date: End datetime

        Returns:
            DataFrame with OHLCV data
        """
        # Look for CSV file
        csv_path = self.raw_dir / f"{symbol}_{timeframe}.csv"

        if not csv_path.exists():
            # Try alternative naming
            csv_path = self.raw_dir / f"{symbol.lower()}_{timeframe.lower()}.csv"

        if not csv_path.exists():
            logger.warning(f"CSV file not found: {csv_path}, generating sample data")
            return self._generate_sample_data(symbol, timeframe, start_date, end_date)

        # Read CSV
        df = pd.read_csv(csv_path, parse_dates=['time'], index_col='time')

        # Ensure UTC timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')

        # Filter by date range
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        return df

    def _generate_sample_data(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Generate realistic sample OHLCV data for testing.

        Uses geometric Brownian motion to simulate price movements.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string
            start_date: Start datetime
            end_date: End datetime

        Returns:
            DataFrame with simulated OHLCV data
        """
        logger.info(f"Generating sample data for {symbol} {timeframe}")

        # Timeframe to minutes mapping
        tf_minutes = {
            "M1": 1, "M5": 5, "M15": 15, "M30": 30,
            "H1": 60, "H4": 240, "D1": 1440
        }

        minutes = tf_minutes.get(timeframe, 60)

        # Generate date range
        freq = f"{minutes}min"
        dates = pd.date_range(start=start_date, end=end_date, freq=freq)

        # Starting price based on symbol
        start_prices = {
            "EURUSD": 1.1000,
            "GBPUSD": 1.2500,
            "USDJPY": 110.00,
            "XAUUSD": 1800.00,
        }

        start_price = start_prices.get(symbol, 1.0)

        # Volatility based on symbol
        volatilities = {
            "EURUSD": 0.0001,
            "GBPUSD": 0.00012,
            "USDJPY": 0.0001,
            "XAUUSD": 0.0015,
        }

        vol = volatilities.get(symbol, 0.0001) * np.sqrt(minutes / 60)

        # Generate returns using geometric Brownian motion
        np.random.seed(42)  # Reproducibility
        n = len(dates)
        returns = np.random.normal(0, vol, n)

        # Generate close prices
        close = start_price * np.exp(np.cumsum(returns))

        # Generate OHLC from close
        high_offset = np.abs(np.random.normal(0, vol * 0.5, n))
        low_offset = np.abs(np.random.normal(0, vol * 0.5, n))

        high = close * (1 + high_offset)
        low = close * (1 - low_offset)

        # Open is previous close with small gap
        open_prices = np.roll(close, 1)
        open_prices[0] = start_price
        open_prices = open_prices * (1 + np.random.normal(0, vol * 0.1, n))

        # Ensure OHLC consistency
        high = np.maximum(high, np.maximum(open_prices, close))
        low = np.minimum(low, np.minimum(open_prices, close))

        # Generate volume
        base_volume = 1000 if symbol in ["EURUSD", "GBPUSD"] else 500
        volume = np.random.poisson(base_volume, n)

        # Create DataFrame
        df = pd.DataFrame({
            'open': open_prices,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        }, index=dates)

        df.index.name = 'time'
        df.index = df.index.tz_localize('UTC')

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess OHLCV data.

        Operations:
        - Remove duplicates
        - Handle missing values
        - Detect and handle outliers
        - Validate OHLCV consistency

        Args:
            df: Raw OHLCV DataFrame

        Returns:
            Cleaned DataFrame
        """
        logger.info(f"Cleaning data: {len(df)} rows")
        original_len = len(df)

        df = df.copy()

        # 1. Remove duplicates
        df = df[~df.index.duplicated(keep='first')]

        # 2. Sort by index
        df = df.sort_index()

        # 3. Handle missing values
        df = self._handle_missing_values(df)

        # 4. Detect and handle outliers
        df = self._handle_outliers(df)

        # 5. Validate OHLCV consistency
        df = self._fix_ohlcv_consistency(df)

        logger.info(f"Cleaning complete: {original_len} -> {len(df)} rows")
        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in OHLCV data.

        Uses forward fill for price columns, zero fill for volume.

        Args:
            df: DataFrame with potential missing values

        Returns:
            DataFrame with missing values handled
        """
        # Forward fill price columns
        price_cols = ['open', 'high', 'low', 'close']
        df[price_cols] = df[price_cols].ffill()

        # Backfill remaining NaN at start
        df[price_cols] = df[price_cols].bfill()

        # Zero fill volume
        if 'volume' in df.columns:
            df['volume'] = df['volume'].fillna(0)

        return df

    def _handle_outliers(
        self,
        df: pd.DataFrame,
        method: str = "iqr",
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Detect and handle outliers using IQR method.

        Args:
            df: DataFrame to check
            method: Detection method ('iqr' or 'zscore')
            threshold: Threshold for outlier detection

        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()

        # Calculate returns for outlier detection
        returns = df['close'].pct_change()

        if method == "iqr":
            Q1 = returns.quantile(0.25)
            Q3 = returns.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            outlier_mask = (returns < lower_bound) | (returns > upper_bound)

        elif method == "zscore":
            mean = returns.mean()
            std = returns.std()
            z_scores = np.abs((returns - mean) / std)
            outlier_mask = z_scores > threshold
        else:
            raise ValueError(f"Unknown outlier method: {method}")

        n_outliers = outlier_mask.sum()

        if n_outliers > 0:
            logger.warning(f"Detected {n_outliers} outliers, clipping values")

            # For outliers, use interpolation
            for col in ['open', 'high', 'low', 'close']:
                df.loc[outlier_mask, col] = np.nan
                df[col] = df[col].interpolate(method='linear')

        return df

    def _fix_ohlcv_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure OHLCV data is internally consistent.

        Rules:
        - High >= max(Open, Close)
        - Low <= min(Open, Close)
        - High >= Low

        Args:
            df: DataFrame to validate

        Returns:
            Consistent DataFrame
        """
        df = df.copy()

        # Fix High
        df['high'] = df[['open', 'high', 'low', 'close']].max(axis=1)

        # Fix Low
        df['low'] = df[['open', 'high', 'low', 'close']].min(axis=1)

        # Ensure positive volume
        if 'volume' in df.columns:
            df['volume'] = df['volume'].clip(lower=0)

        return df

    def _validate_ohlcv(self, df: pd.DataFrame, symbol: str) -> None:
        """
        Validate OHLCV data integrity.

        Args:
            df: DataFrame to validate
            symbol: Symbol for context in error messages

        Raises:
            DataValidationError: If validation fails
        """
        if df.empty:
            raise DataValidationError(f"Empty DataFrame for {symbol}")

        required_cols = ['open', 'high', 'low', 'close']
        missing_cols = set(required_cols) - set(df.columns)

        if missing_cols:
            raise DataValidationError(f"Missing columns: {missing_cols}")

        # Check for NaN in critical columns
        nan_counts = df[required_cols].isna().sum()
        if nan_counts.any():
            logger.warning(f"NaN values found: {nan_counts.to_dict()}")

        # Check OHLCV consistency
        invalid_high = (df['high'] < df[['open', 'close']].max(axis=1)).sum()
        invalid_low = (df['low'] > df[['open', 'close']].min(axis=1)).sum()

        if invalid_high > 0 or invalid_low > 0:
            logger.warning(f"OHLCV inconsistencies: {invalid_high} high, {invalid_low} low")

        # Check for negative prices
        if (df[required_cols] <= 0).any().any():
            raise DataValidationError(f"Negative or zero prices found in {symbol}")

        logger.info(f"Data validation passed for {symbol}")

    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """
        Load data from cache if available and not expired.

        Args:
            cache_key: Cache key identifier

        Returns:
            Cached DataFrame or None if not available
        """
        cache_file = self.cache_dir / f"{cache_key}.parquet"

        if not cache_file.exists():
            return None

        # Check expiry
        file_mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if datetime.now() - file_mtime > timedelta(hours=self.cache_expiry_hours):
            logger.info(f"Cache expired for {cache_key}")
            return None

        try:
            df = pd.read_parquet(cache_file)
            return df
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return None

    def _save_to_cache(self, cache_key: str, df: pd.DataFrame) -> None:
        """
        Save data to cache.

        Args:
            cache_key: Cache key identifier
            df: DataFrame to cache
        """
        cache_file = self.cache_dir / f"{cache_key}.parquet"

        try:
            df.to_parquet(cache_file, engine='pyarrow')
            logger.debug(f"Cached data: {cache_key}")
        except Exception as e:
            logger.warning(f"Failed to cache data: {e}")

    def save_processed_data(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        suffix: str = ""
    ) -> Path:
        """
        Save processed data to disk.

        Args:
            df: Processed DataFrame
            symbol: Trading symbol
            timeframe: Timeframe
            suffix: Optional filename suffix

        Returns:
            Path to saved file
        """
        filename = f"{symbol}_{timeframe}"
        if suffix:
            filename += f"_{suffix}"
        filename += ".parquet"

        filepath = self.processed_dir / filename
        df.to_parquet(filepath, engine='pyarrow')

        logger.info(f"Saved processed data: {filepath}")
        return filepath

    def load_processed_data(
        self,
        symbol: str,
        timeframe: str,
        suffix: str = ""
    ) -> pd.DataFrame:
        """
        Load processed data from disk.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe
            suffix: Optional filename suffix

        Returns:
            Loaded DataFrame
        """
        filename = f"{symbol}_{timeframe}"
        if suffix:
            filename += f"_{suffix}"
        filename += ".parquet"

        filepath = self.processed_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Processed data not found: {filepath}")

        df = pd.read_parquet(filepath)
        logger.info(f"Loaded processed data: {filepath}")
        return df

    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics for OHLCV data.

        Args:
            df: OHLCV DataFrame

        Returns:
            Dictionary with summary statistics
        """
        summary = {
            "rows": len(df),
            "start_date": str(df.index.min()),
            "end_date": str(df.index.max()),
            "columns": list(df.columns),
            "missing_values": df.isna().sum().to_dict(),
            "price_range": {
                "min": float(df['low'].min()),
                "max": float(df['high'].max()),
                "mean": float(df['close'].mean()),
            },
            "returns_stats": {
                "mean": float(df['close'].pct_change().mean()),
                "std": float(df['close'].pct_change().std()),
                "skew": float(df['close'].pct_change().skew()),
                "kurtosis": float(df['close'].pct_change().kurtosis()),
            }
        }

        return summary
