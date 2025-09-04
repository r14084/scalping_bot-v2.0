"""
AI Module for Scalping Bot
Random Forest classifier for signal enhancement and position sizing
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import pickle
import os
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


@dataclass
class AISignalAnalysis:
    """AI analysis result for scalping signals"""
    recommendation: str  # 'TAKE', 'SKIP', 'REDUCE_SIZE', 'INCREASE_SIZE'
    confidence: float    # 0-1 AI confidence
    position_multiplier: float  # Position size adjustment (0.5-2.0)
    risk_score: float   # Market risk assessment (0-1)
    market_regime: str  # 'TRENDING', 'RANGING', 'VOLATILE', 'CHOPPY'
    feature_importance: Dict[str, float]


class ScalpAI:
    """
    Random Forest AI for scalping signal analysis
    """
    
    def __init__(self, state_manager=None):
        self.logger = logging.getLogger(__name__)
        
        # Models
        self.signal_classifier = None
        self.market_regime_classifier = None
        self.scaler = StandardScaler()
        
        # State manager for persistent ML data
        self.state_manager = state_manager
        
        # Training data - load from state manager if available
        if self.state_manager:
            self.training_data = self.state_manager.ml_data
            self.logger.info(f"Loaded {len(self.training_data)} ML training samples from state")
        else:
            self.training_data = []
            
        self.model_version = "1.0"
        self.last_training = None
        
        # Model files
        self.model_dir = "scalp_bot-v2/models"
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load existing models
        self.load_models()
        
        # Feature names for consistency
        self.feature_names = [
            'rsi', 'rsi_change', 'price_change_1m', 'price_change_5m',
            'volume_ratio', 'atr_ratio', 'trendline_strength', 'sr_strength',
            'break_magnitude', 'distance_to_sr', 'time_of_day', 'volatility',
            'momentum_1m', 'momentum_5m', 'support_resistance_ratio',
            'price_position_in_range', 'recent_breakout_count'
        ]
    
    def extract_features(self, signal_data: Dict, market_data: Dict) -> np.ndarray:
        """
        Extract AI features from signal and market data
        """
        try:
            # Basic technical indicators - with comprehensive None handling
            rsi = signal_data.get('rsi', 50.0) or 50.0
            price = signal_data.get('current_price', 0) or 0
            volume_ratio = signal_data.get('volume_ratio', 1.0) or 1.0
            
            # Handle None/zero price early
            if price is None or price == 0:
                price = 50000  # Default price fallback
            
            # Price changes with None safety
            price_history = market_data.get('price_history', [price] * 10) or [price] * 10
            
            # Ensure price history has valid values
            price_history = [p if p is not None and p > 0 else price for p in price_history]
            
            price_change_1m = 0
            price_change_5m = 0
            
            if len(price_history) > 1 and price_history[-2] and price_history[-2] > 0:
                price_change_1m = (price - price_history[-2]) / price_history[-2]
            
            if len(price_history) > 5 and price_history[-6] and price_history[-6] > 0:
                price_change_5m = (price - price_history[-6]) / price_history[-6]
            
            # RSI momentum with None safety
            rsi_history = market_data.get('rsi_history', [rsi] * 5) or [rsi] * 5
            rsi_history = [r if r is not None else rsi for r in rsi_history]
            rsi_change = (rsi - rsi_history[-2]) if len(rsi_history) > 1 and rsi_history[-2] else 0
            
            # Volatility measures with None safety
            price_std = np.std(price_history[-10:]) if len(price_history) >= 10 else 0
            atr = market_data.get('atr', price_std) or price_std or 0
            
            # Ensure atr is not None and price is valid
            if atr is None:
                atr = 0
            atr_ratio = (atr / price) if price > 0 and atr is not None else 0
            
            # Trendline and S/R strength
            trendline_strength = signal_data.get('trendline_strength', 0.5)
            sr_strength = signal_data.get('sr_strength', 0.5)
            break_magnitude = signal_data.get('break_magnitude', 0.001)
            
            # Distance to support/resistance with comprehensive None handling
            support_level = signal_data.get('support_level')
            resistance_level = signal_data.get('resistance_level')
            
            # Handle None values with safe defaults
            if support_level is None or support_level == 0:
                support_level = price * 0.99
            if resistance_level is None or resistance_level == 0:
                resistance_level = price * 1.01
                
            # Ensure valid numeric values
            support_level = float(support_level) if support_level else price * 0.99
            resistance_level = float(resistance_level) if resistance_level else price * 1.01
                
            distance_to_sr = min(abs(price - support_level), abs(price - resistance_level)) / price if price > 0 else 0
            
            # Time-based features
            now = datetime.now()
            time_of_day = now.hour + now.minute / 60.0  # 0-24
            
            # Market microstructure with None safety
            highs = market_data.get('highs', [price] * 10) or [price] * 10
            lows = market_data.get('lows', [price] * 10) or [price] * 10
            
            # Clean None values from arrays
            highs = [h if h is not None and h > 0 else price for h in highs]
            lows = [l if l is not None and l > 0 else price for l in lows]
            
            price_range = 0
            price_position = 0.5
            
            if len(highs) >= 10 and len(lows) >= 10:
                high_val = max(highs[-10:])
                low_val = min(lows[-10:])
                if high_val and low_val and high_val > low_val:
                    price_range = high_val - low_val
                    price_position = (price - low_val) / price_range if price_range > 0 else 0.5
            
            # Momentum indicators
            momentum_1m = price_change_1m
            momentum_5m = price_change_5m
            
            # Support/Resistance ratio
            sr_ratio = resistance_level / support_level if (support_level and support_level > 0) else 1.0
            
            # Recent breakout activity
            recent_signals = market_data.get('recent_signal_count', 0)
            
            # Volatility normalized
            volatility = atr_ratio * 1000  # Scale for better feature importance
            
            features = np.array([
                rsi, rsi_change, price_change_1m * 1000, price_change_5m * 1000,
                volume_ratio, atr_ratio * 1000, trendline_strength, sr_strength,
                break_magnitude * 1000, distance_to_sr * 1000, time_of_day,
                volatility, momentum_1m * 1000, momentum_5m * 1000, sr_ratio,
                price_position, recent_signals
            ])
            
            return features.reshape(1, -1)
            
        except Exception as e:
            self.logger.error(f"Error extracting features: {e}")
            # Return default features
            return np.zeros((1, len(self.feature_names)))
    
    def analyze_market_regime(self, market_data: Dict) -> str:
        """
        Classify current market regime
        """
        try:
            if self.market_regime_classifier is None:
                return 'UNKNOWN'
            
            features = self.extract_features({}, market_data)
            
            # Add regime-specific features
            price_history = market_data.get('price_history', [])
            if len(price_history) >= 20:
                # Trend strength
                returns = np.diff(price_history[-20:]) / np.array(price_history[-20:-1])
                trend_strength = abs(np.mean(returns)) / np.std(returns) if np.std(returns) > 0 else 0
                
                # Range-bound detection
                price_range = max(price_history[-20:]) - min(price_history[-20:])
                avg_price = np.mean(price_history[-20:])
                range_ratio = price_range / avg_price
                
                if trend_strength > 2.0:
                    return 'TRENDING'
                elif range_ratio < 0.02:
                    return 'RANGING'
                elif range_ratio > 0.05:
                    return 'VOLATILE'
                else:
                    return 'CHOPPY'
            
            return 'UNKNOWN'
            
        except Exception as e:
            self.logger.error(f"Error analyzing market regime: {e}")
            return 'UNKNOWN'
    
    def analyze_signal(self, signal_data: Dict, market_data: Dict) -> AISignalAnalysis:
        """
        Analyze scalping signal with AI
        """
        try:
            # Extract features
            features = self.extract_features(signal_data, market_data)
            
            # Market regime analysis
            market_regime = self.analyze_market_regime(market_data)
            
            # Default analysis if no model
            if self.signal_classifier is None:
                return self._default_analysis(signal_data, market_regime)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Get prediction and probabilities
            prediction = self.signal_classifier.predict(features_scaled)[0]
            probabilities = self.signal_classifier.predict_proba(features_scaled)[0]
            
            # Get feature importance
            feature_importance = dict(zip(
                self.feature_names, 
                self.signal_classifier.feature_importances_
            ))
            
            # Calculate confidence (max probability)
            confidence = max(probabilities)
            
            # Determine recommendation
            if prediction == 1 and confidence > 0.7:
                recommendation = 'TAKE'
                position_multiplier = min(1.5, confidence * 2.0)
            elif prediction == 1 and confidence > 0.6:
                recommendation = 'REDUCE_SIZE'
                position_multiplier = 0.7
            elif prediction == 0 or confidence < 0.55:
                recommendation = 'SKIP'
                position_multiplier = 0.0
            else:
                recommendation = 'TAKE'
                position_multiplier = 1.0
            
            # Adjust based on market regime
            if market_regime == 'CHOPPY':
                position_multiplier *= 0.5
            elif market_regime == 'TRENDING':
                position_multiplier *= 1.2
            elif market_regime == 'VOLATILE':
                position_multiplier *= 0.8
            
            # Calculate risk score
            volatility = signal_data.get('atr_ratio', 0.001)
            volume_ratio = signal_data.get('volume_ratio', 1.0) or 1.0  # Handle None
            risk_score = min(1.0, volatility * 100 + (1/volume_ratio) * 0.3)
            
            return AISignalAnalysis(
                recommendation=recommendation,
                confidence=confidence,
                position_multiplier=position_multiplier,
                risk_score=risk_score,
                market_regime=market_regime,
                feature_importance=feature_importance
            )
            
        except Exception as e:
            self.logger.error(f"Error in AI signal analysis: {e}")
            return self._default_analysis(signal_data, 'UNKNOWN')
    
    def _default_analysis(self, signal_data: Dict, market_regime: str) -> AISignalAnalysis:
        """
        Default analysis when no AI model is available
        """
        # Simple rule-based analysis
        confidence = signal_data.get('confidence', 0.6)
        volume_ratio = signal_data.get('volume_ratio', 1.0)
        
        if confidence > 0.8 and volume_ratio > 1.5:
            recommendation = 'TAKE'
            position_multiplier = 1.2
        elif confidence > 0.7:
            recommendation = 'TAKE'
            position_multiplier = 1.0
        elif confidence > 0.6:
            recommendation = 'REDUCE_SIZE'
            position_multiplier = 0.7
        else:
            recommendation = 'SKIP'
            position_multiplier = 0.0
        
        return AISignalAnalysis(
            recommendation=recommendation,
            confidence=confidence,
            position_multiplier=position_multiplier,
            risk_score=0.5,
            market_regime=market_regime,
            feature_importance={}
        )
    
    def record_trade_outcome(self, signal_data: Dict, market_data: Dict, 
                           trade_result: Dict):
        """
        Record trade outcome for model training
        """
        try:
            features = self.extract_features(signal_data, market_data).flatten()
            
            # Determine label (1 = profitable, 0 = loss)
            pnl = trade_result.get('pnl', 0)
            label = 1 if pnl > 0 else 0
            
            # Store training data
            self.training_data.append({
                'features': features.tolist(),
                'label': label,
                'pnl': pnl,
                'timestamp': datetime.now(),
                'symbol': trade_result.get('symbol', ''),
                'signal_type': signal_data.get('signal_type', '')
            })
            
            # Limit training data size
            if len(self.training_data) > 1000:
                self.training_data = self.training_data[-800:]
            
            # Save to state manager if available for persistence
            if self.state_manager:
                self.state_manager.append_ml_sample(self.training_data[-1])
                
            self.logger.info(f"📈 ML Data: Recorded trade outcome PnL=${pnl:.2f}, Label={label}, Total samples: {len(self.training_data)}")
            
        except Exception as e:
            self.logger.error(f"Error recording trade outcome: {e}")
    
    def should_retrain(self) -> bool:
        """
        Check if model should be retrained
        """
        if len(self.training_data) < 50:
            return False
        
        if self.last_training is None:
            return True
        
        # Retrain every 100 trades or 24 hours
        time_since_training = datetime.now() - self.last_training
        return (len(self.training_data) % 100 == 0 or 
                time_since_training > timedelta(hours=24))
    
    def train_model(self):
        """
        Train Random Forest model with collected data
        """
        try:
            if len(self.training_data) < 20:
                self.logger.info("Insufficient data for training")
                return False
            
            self.logger.info(f"Training AI model with {len(self.training_data)} samples")
            
            # Prepare data
            X = np.array([sample['features'] for sample in self.training_data])
            y = np.array([sample['label'] for sample in self.training_data])
            
            # Handle class imbalance
            unique_classes, counts = np.unique(y, return_counts=True)
            class_weights = 'balanced' if len(unique_classes) > 1 else None
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if len(unique_classes) > 1 else None
            )
            
            # Scale features
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train Random Forest
            self.signal_classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=3,
                class_weight=class_weights,
                random_state=42,
                n_jobs=-1
            )
            
            self.signal_classifier.fit(X_train_scaled, y_train)
            
            # Evaluate model
            train_score = self.signal_classifier.score(X_train_scaled, y_train)
            test_score = self.signal_classifier.score(X_test_scaled, y_test)
            
            self.logger.info(f"Model trained - Train accuracy: {train_score:.3f}, Test accuracy: {test_score:.3f}")
            
            # Save model
            self.save_models()
            self.last_training = datetime.now()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error training model: {e}")
            return False
    
    def save_models(self):
        """
        Save trained models to disk
        """
        try:
            model_data = {
                'signal_classifier': self.signal_classifier,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'model_version': self.model_version,
                'last_training': self.last_training,
                'training_data_size': len(self.training_data)
            }
            
            model_path = os.path.join(self.model_dir, 'scalp_ai_model.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            self.logger.info(f"AI model saved to {model_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")
    
    def load_models(self):
        """
        Load trained models from disk
        """
        try:
            model_path = os.path.join(self.model_dir, 'scalp_ai_model.pkl')
            if not os.path.exists(model_path):
                self.logger.info("No existing AI model found, starting fresh")
                return
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.signal_classifier = model_data.get('signal_classifier')
            self.scaler = model_data.get('scaler', StandardScaler())
            self.feature_names = model_data.get('feature_names', self.feature_names)
            self.model_version = model_data.get('model_version', '1.0')
            self.last_training = model_data.get('last_training')
            
            self.logger.info(f"AI model loaded successfully (version {self.model_version})")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            self.signal_classifier = None
    
    def get_model_stats(self) -> Dict:
        """
        Get current model statistics
        """
        return {
            'model_loaded': self.signal_classifier is not None,
            'training_samples': len(self.training_data),
            'last_training': self.last_training.isoformat() if self.last_training else None,
            'model_version': self.model_version,
            'feature_count': len(self.feature_names)
        }
    
    def print_feature_importance(self):
        """
        Print feature importance from trained model
        """
        if self.signal_classifier is None:
            self.logger.info("No trained model available")
            return
        
        importances = self.signal_classifier.feature_importances_
        feature_imp = list(zip(self.feature_names, importances))
        feature_imp.sort(key=lambda x: x[1], reverse=True)
        
        self.logger.info("🤖 AI Feature Importance:")
        for feature, importance in feature_imp[:10]:
            self.logger.info(f"  {feature}: {importance:.3f}")
    
    def get_ai_insights(self) -> str:
        """
        Get AI insights summary
        """
        if self.signal_classifier is None:
            return "AI model not yet trained - using rule-based analysis"
        
        stats = self.get_model_stats()
        return f"AI Model Active | {stats['training_samples']} samples | Last trained: {stats['last_training']}"