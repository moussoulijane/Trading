"""
Machine Learning Trading Strategies
===================================

ML-based strategies using XGBoost, Random Forest, and ensemble methods.
"""

from typing import Any, Dict, List, Optional, Tuple
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from .base import BaseStrategy


class XGBoostStrategy(BaseStrategy):
    """
    XGBoost-based classification strategy.

    Uses XGBoost to predict BUY/SELL/HOLD signals based on features.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.01,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 1,
        probability_threshold: float = 0.6,
        use_hold_class: bool = True,
        atr_sl_multiplier: float = 2.0,
        risk_reward: float = 2.0
    ):
        """
        Initialize XGBoost Strategy.

        Args:
            feature_names: List of feature column names
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            subsample: Subsample ratio
            colsample_bytree: Column subsample ratio
            min_child_weight: Minimum child weight
            probability_threshold: Minimum probability for signal
            use_hold_class: Whether to use 3-class (BUY/HOLD/SELL) or 2-class
            atr_sl_multiplier: ATR multiplier for stop loss
            risk_reward: Risk-reward ratio for take profit
        """
        super().__init__(
            name="XGBoost",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            probability_threshold=probability_threshold,
            use_hold_class=use_hold_class,
            atr_sl_multiplier=atr_sl_multiplier,
            risk_reward=risk_reward
        )

        self.feature_names = feature_names or []
        self.model = None
        self.feature_importance_df = None
        self.label_encoder = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> "XGBoostStrategy":
        """
        Train the XGBoost model.

        Args:
            X: Training features
            y: Training labels (1=BUY, -1=SELL, 0=HOLD)
            X_val: Validation features
            y_val: Validation labels

        Returns:
            Self for method chaining
        """
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError("XGBoost not installed. Run: pip install xgboost")

        logger.info(f"Training XGBoost on {len(X)} samples")

        # Store feature names
        if not self.feature_names:
            self.feature_names = list(X.columns)

        # Prepare labels
        if self.params['use_hold_class']:
            # Map -1, 0, 1 to 0, 1, 2
            y_train = y.map({-1: 0, 0: 1, 1: 2})
            n_classes = 3
            objective = 'multi:softprob'
        else:
            # Binary: combine HOLD with opposite or filter out
            y_train = (y == 1).astype(int)
            n_classes = 2
            objective = 'binary:logistic'

        # Create model
        self.model = XGBClassifier(
            n_estimators=self.params['n_estimators'],
            max_depth=self.params['max_depth'],
            learning_rate=self.params['learning_rate'],
            subsample=self.params['subsample'],
            colsample_bytree=self.params['colsample_bytree'],
            min_child_weight=self.params['min_child_weight'],
            objective=objective,
            eval_metric='mlogloss' if n_classes > 2 else 'logloss',
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False
        )

        # Fit with early stopping if validation data provided
        if X_val is not None and y_val is not None:
            if self.params['use_hold_class']:
                y_val_prep = y_val.map({-1: 0, 0: 1, 1: 2})
            else:
                y_val_prep = (y_val == 1).astype(int)

            self.model.fit(
                X[self.feature_names], y_train,
                eval_set=[(X_val[self.feature_names], y_val_prep)],
                verbose=False
            )
        else:
            self.model.fit(X[self.feature_names], y_train, verbose=False)

        # Store feature importance
        self.feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        self.is_fitted = True
        logger.info(f"XGBoost training complete. Best iteration: {self.model.best_iteration if hasattr(self.model, 'best_iteration') else 'N/A'}")

        return self

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions.

        Args:
            X: Features DataFrame

        Returns:
            Tuple of (predictions, probabilities)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        proba = self.model.predict_proba(X[self.feature_names])
        predictions = self.model.predict(X[self.feature_names])

        if self.params['use_hold_class']:
            # Map back: 0->-1, 1->0, 2->1
            predictions = np.array([{0: -1, 1: 0, 2: 1}.get(p, 0) for p in predictions])

        return predictions, proba

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal using ML model."""
        if not self.is_fitted:
            return 0

        # Get features for current bar
        try:
            features = pd.DataFrame({
                f: [engine.get_feature(bar_idx, f)]
                for f in self.feature_names
            })
        except (KeyError, AttributeError) as e:
            logger.warning(f"Missing feature: {e}")
            return 0

        # Check for NaN
        if features.isna().any().any():
            return 0

        # Predict
        predictions, proba = self.predict(features)

        prediction = predictions[0]
        max_proba = proba[0].max()

        # Apply probability threshold
        if max_proba < self.params['probability_threshold']:
            return 0

        # Check for existing position
        if engine.has_position():
            pos = engine.get_current_position()

            # Exit on opposite signal
            if prediction != 0 and prediction != pos.direction:
                engine.close_position_signal(bar_idx, 'ML_SIGNAL_REVERSE')

            return 0

        return int(prediction)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance from trained model."""
        return self.feature_importance_df

    def save_model(self, path: str) -> None:
        """Save trained model to disk."""
        if not self.is_fitted:
            raise ValueError("No model to save")

        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'params': self.params,
                'feature_importance': self.feature_importance_df
            }, f)

        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> "XGBoostStrategy":
        """Load trained model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.model = data['model']
        self.feature_names = data['feature_names']
        self.params.update(data['params'])
        self.feature_importance_df = data['feature_importance']
        self.is_fitted = True

        logger.info(f"Model loaded from {path}")
        return self

    def calculate_stop_loss(
        self,
        entry_price: float,
        direction: int,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """Calculate stop loss."""
        try:
            atr = engine.get_feature(bar_idx, 'atr')
        except (KeyError, AttributeError):
            atr = entry_price * 0.01

        stop_distance = atr * self.params['atr_sl_multiplier']

        if direction == 1:
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance

    def calculate_take_profit(
        self,
        entry_price: float,
        direction: int,
        stop_loss: float,
        engine: Any,
        bar_idx: int
    ) -> Optional[float]:
        """Calculate take profit."""
        stop_distance = abs(entry_price - stop_loss)
        tp_distance = stop_distance * self.params['risk_reward']

        if direction == 1:
            return entry_price + tp_distance
        else:
            return entry_price - tp_distance


class RandomForestStrategy(BaseStrategy):
    """
    Random Forest-based classification strategy.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        n_estimators: int = 200,
        max_depth: int = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        probability_threshold: float = 0.6,
        atr_sl_multiplier: float = 2.0,
        risk_reward: float = 2.0
    ):
        """
        Initialize Random Forest Strategy.
        """
        super().__init__(
            name="RandomForest",
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            probability_threshold=probability_threshold,
            atr_sl_multiplier=atr_sl_multiplier,
            risk_reward=risk_reward
        )

        self.feature_names = feature_names or []
        self.model = None
        self.feature_importance_df = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> "RandomForestStrategy":
        """Train the Random Forest model."""
        from sklearn.ensemble import RandomForestClassifier

        logger.info(f"Training Random Forest on {len(X)} samples")

        if not self.feature_names:
            self.feature_names = list(X.columns)

        # Prepare labels (map to 0, 1, 2)
        y_train = y.map({-1: 0, 0: 1, 1: 2})

        self.model = RandomForestClassifier(
            n_estimators=self.params['n_estimators'],
            max_depth=self.params['max_depth'],
            min_samples_split=self.params['min_samples_split'],
            min_samples_leaf=self.params['min_samples_leaf'],
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X[self.feature_names], y_train)

        # Feature importance
        self.feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        self.is_fitted = True
        logger.info("Random Forest training complete")

        return self

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        proba = self.model.predict_proba(X[self.feature_names])
        predictions = self.model.predict(X[self.feature_names])

        # Map back
        predictions = np.array([{0: -1, 1: 0, 2: 1}.get(p, 0) for p in predictions])

        return predictions, proba

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal."""
        if not self.is_fitted:
            return 0

        try:
            features = pd.DataFrame({
                f: [engine.get_feature(bar_idx, f)]
                for f in self.feature_names
            })
        except (KeyError, AttributeError):
            return 0

        if features.isna().any().any():
            return 0

        predictions, proba = self.predict(features)

        prediction = predictions[0]
        max_proba = proba[0].max()

        if max_proba < self.params['probability_threshold']:
            return 0

        if engine.has_position():
            pos = engine.get_current_position()
            if prediction != 0 and prediction != pos.direction:
                engine.close_position_signal(bar_idx, 'ML_SIGNAL_REVERSE')
            return 0

        return int(prediction)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        return self.feature_importance_df


class EnsembleStrategy(BaseStrategy):
    """
    Ensemble strategy combining multiple ML models.

    Uses voting or weighted averaging to combine predictions.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        voting: str = 'soft',  # 'soft' or 'hard'
        probability_threshold: float = 0.6,
        min_agreement: int = 2,  # Minimum models agreeing
        atr_sl_multiplier: float = 2.0,
        risk_reward: float = 2.0
    ):
        """
        Initialize Ensemble Strategy.

        Args:
            feature_names: Feature column names
            voting: Voting method ('soft' for probability avg, 'hard' for majority)
            probability_threshold: Minimum probability for signal
            min_agreement: Minimum number of models that must agree
            atr_sl_multiplier: ATR multiplier for stop loss
            risk_reward: Risk-reward ratio
        """
        super().__init__(
            name="Ensemble",
            voting=voting,
            probability_threshold=probability_threshold,
            min_agreement=min_agreement,
            atr_sl_multiplier=atr_sl_multiplier,
            risk_reward=risk_reward
        )

        self.feature_names = feature_names or []
        self.models: List[Tuple[str, Any]] = []
        self.weights: List[float] = []

    def add_model(self, name: str, model: Any, weight: float = 1.0) -> "EnsembleStrategy":
        """
        Add a model to the ensemble.

        Args:
            name: Model name
            model: Trained model with predict_proba method
            weight: Weight for this model's predictions

        Returns:
            Self for method chaining
        """
        self.models.append((name, model))
        self.weights.append(weight)
        logger.info(f"Added {name} to ensemble (weight={weight})")
        return self

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> "EnsembleStrategy":
        """
        Train all models in the ensemble.
        """
        if not self.feature_names:
            self.feature_names = list(X.columns)

        logger.info(f"Training ensemble with {len(self.models)} models")

        for name, model in self.models:
            logger.info(f"Training {name}...")
            if hasattr(model, 'fit'):
                model.fit(X, y, X_val, y_val)

        self.is_fitted = True
        return self

    def fit_default_ensemble(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> "EnsembleStrategy":
        """
        Create and train a default ensemble with XGBoost, RF, and LightGBM.
        """
        if not self.feature_names:
            self.feature_names = list(X.columns)

        # XGBoost
        xgb_strategy = XGBoostStrategy(feature_names=self.feature_names)
        xgb_strategy.fit(X, y, X_val, y_val)
        self.add_model('XGBoost', xgb_strategy, weight=1.0)

        # Random Forest
        rf_strategy = RandomForestStrategy(feature_names=self.feature_names)
        rf_strategy.fit(X, y, X_val, y_val)
        self.add_model('RandomForest', rf_strategy, weight=1.0)

        # LightGBM (if available)
        try:
            import lightgbm as lgb

            lgb_model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.01,
                random_state=42,
                verbose=-1
            )

            y_train = y.map({-1: 0, 0: 1, 1: 2})
            lgb_model.fit(X[self.feature_names], y_train)

            # Wrap in a class with predict interface
            class LGBWrapper:
                def __init__(self, model, features):
                    self.model = model
                    self.feature_names = features
                    self.is_fitted = True

                def predict(self, X):
                    proba = self.model.predict_proba(X[self.feature_names])
                    preds = self.model.predict(X[self.feature_names])
                    preds = np.array([{0: -1, 1: 0, 2: 1}.get(p, 0) for p in preds])
                    return preds, proba

            self.add_model('LightGBM', LGBWrapper(lgb_model, self.feature_names), weight=1.0)

        except ImportError:
            logger.warning("LightGBM not available, skipping")

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make ensemble predictions."""
        if not self.models:
            raise ValueError("No models in ensemble")

        all_probas = []
        all_preds = []

        for name, model in self.models:
            if hasattr(model, 'predict'):
                preds, proba = model.predict(X)
                all_preds.append(preds)
                all_probas.append(proba)

        if not all_probas:
            return np.zeros(len(X)), np.zeros((len(X), 3))

        # Normalize weights
        total_weight = sum(self.weights[:len(all_probas)])
        norm_weights = [w / total_weight for w in self.weights[:len(all_probas)]]

        if self.params['voting'] == 'soft':
            # Weighted average of probabilities
            weighted_proba = np.zeros_like(all_probas[0])
            for proba, weight in zip(all_probas, norm_weights):
                weighted_proba += proba * weight

            # Get prediction from averaged probabilities
            predictions = np.argmax(weighted_proba, axis=1)
            predictions = np.array([{0: -1, 1: 0, 2: 1}.get(p, 0) for p in predictions])

            return predictions, weighted_proba

        else:  # Hard voting
            # Majority vote
            all_preds = np.array(all_preds)
            predictions = np.zeros(len(X), dtype=int)

            for i in range(len(X)):
                votes = all_preds[:, i]
                unique, counts = np.unique(votes, return_counts=True)
                max_count = counts.max()

                # Check minimum agreement
                if max_count >= self.params['min_agreement']:
                    predictions[i] = unique[counts.argmax()]
                else:
                    predictions[i] = 0  # HOLD if no agreement

            # Average probabilities for confidence
            avg_proba = np.mean(all_probas, axis=0)

            return predictions, avg_proba

    def get_signal(self, engine: Any, bar_idx: int) -> int:
        """Generate trading signal."""
        if not self.is_fitted or not self.models:
            return 0

        try:
            features = pd.DataFrame({
                f: [engine.get_feature(bar_idx, f)]
                for f in self.feature_names
            })
        except (KeyError, AttributeError):
            return 0

        if features.isna().any().any():
            return 0

        predictions, proba = self.predict(features)

        prediction = predictions[0]
        max_proba = proba[0].max()

        if max_proba < self.params['probability_threshold']:
            return 0

        if engine.has_position():
            pos = engine.get_current_position()
            if prediction != 0 and prediction != pos.direction:
                engine.close_position_signal(bar_idx, 'ML_SIGNAL_REVERSE')
            return 0

        return int(prediction)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get averaged feature importance from all models."""
        importance_dfs = []

        for name, model in self.models:
            if hasattr(model, 'get_feature_importance'):
                imp = model.get_feature_importance()
                if imp is not None:
                    imp = imp.copy()
                    imp.columns = ['feature', f'importance_{name}']
                    importance_dfs.append(imp)

        if not importance_dfs:
            return None

        # Merge all importance dataframes
        merged = importance_dfs[0]
        for df in importance_dfs[1:]:
            merged = merged.merge(df, on='feature', how='outer')

        # Calculate average importance
        imp_cols = [c for c in merged.columns if c.startswith('importance_')]
        merged['importance_avg'] = merged[imp_cols].mean(axis=1)
        merged = merged.sort_values('importance_avg', ascending=False)

        return merged
