"""
Scalping Strategy V2 Module
Implements EMA crossover strategy with RSI signals on 5m timeframe
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass


@dataclass
class ScalpSignal:
    """Scalping signal data structure"""
    symbol: str
    direction: str  # 'BUY' or 'SELL'
    entry_price: float
    stop_loss: float
    take_profit: float
    signal_type: str  # 'EMA_CROSS_BULLISH', 'EMA_CROSS_BEARISH', 'RSI_OVERSOLD', 'RSI_OVERBOUGHT'
    confidence: float  # 0-1 score
    reason: str
    timestamp: datetime
    ema12: Optional[float] = None
    ema21: Optional[float] = None
    ema99: Optional[float] = None
    ema_separation: Optional[float] = None
    volume_ratio: Optional[float] = None
    rsi: Optional[float] = None


class ScalpingStrategy:
    """
    EMA Crossover scalping strategy with RSI confirmation
    Uses EMA12/EMA21 crossovers and RSI<30/RSI>70 signals on 5m timeframe
    """
    
    def __init__(self, config):
        # Handle both dict and dataclass config
        if hasattr(config, 'scalping_settings'):
            self.config = config.scalping_settings
            self.filters = config.signal_filters
            self.full_config = config  # Keep reference to full config
        else:
            self.config = config['scalping_settings']
            self.filters = config['signal_filters']
            self.full_config = config  # Keep reference to full config
            
        self.logger = logging.getLogger(__name__)
        
        # EMA Strategy parameters
        self.lookback = self.config.lookback_periods
        self.ema12_period = 12
        self.ema21_period = 21
        self.ema99_period = 99  # Trend bias filter
        self.rsi_period = 14
        self.rsi_oversold = 25  # More extreme for secondary signals
        self.rsi_overbought = 75  # More extreme for secondary signals
        self.volume_spike = self.config.volume_spike_multiplier
        
        # EMA99 pullback parameters
        self.min_separation_bars = getattr(self.config, 'min_separation_bars', 50)  # Min bars away from EMA99
        self.pullback_touch_threshold = getattr(self.config, 'pullback_touch_threshold', 0.002)  # 0.2% touch tolerance
        
        # ATR-based TP/SL parameters
        self.atr_period = getattr(self.config, 'atr_period', 14)
        self.atr_sl_multiplier = getattr(self.config, 'atr_sl_multiplier', 1.5)  # SL = ATR * 1.5
        self.risk_reward_ratio = getattr(self.config, 'risk_reward_ratio', 2.0)  # RR = 1:2 default
        
    def calculate_ema(self, values: np.ndarray, period: int) -> np.ndarray:
        """
        Calculate Exponential Moving Average
        """
        if len(values) < period:
            return np.array([])
        
        alpha = 2.0 / (period + 1.0)
        ema = np.zeros(len(values))
        ema[0] = values[0]
        
        for i in range(1, len(values)):
            ema[i] = alpha * values[i] + (1 - alpha) * ema[i-1]
        
        return ema
    
    def detect_ema_crossover(self, closes: np.ndarray) -> Dict:
        """
        Detect EMA12/EMA21/EMA99 crossovers with trend bias
        """
        if len(closes) < max(self.ema12_period, self.ema21_period, self.ema99_period) + 2:
            return {}
        
        # Calculate EMAs
        ema12 = self.calculate_ema(closes, self.ema12_period)
        ema21 = self.calculate_ema(closes, self.ema21_period)
        ema99 = self.calculate_ema(closes, self.ema99_period)
        
        if len(ema12) < 2 or len(ema21) < 2 or len(ema99) < 2:
            return {}
        
        # Current and previous EMA values
        ema12_current = ema12[-1]
        ema12_prev = ema12[-2]
        ema21_current = ema21[-1]
        ema21_prev = ema21[-2]
        ema99_current = ema99[-1]
        
        # Determine trend bias from EMA99
        trend_bias = "neutral"
        if ema12_current > ema99_current and ema21_current > ema99_current:
            trend_bias = "bullish"
        elif ema12_current < ema99_current and ema21_current < ema99_current:
            trend_bias = "bearish"
        
        crossover_data = {
            'ema12': ema12_current,
            'ema21': ema21_current,
            'ema99': ema99_current,
            'trend_bias': trend_bias,
            'separation': abs(ema12_current - ema21_current) / ema21_current,
            'bullish_cross': False,
            'bearish_cross': False
        }
        
        # Detect crossovers - primary signals (less restrictive for more opportunities)
        # Bullish crossover: EMA12 crosses above EMA21 
        if (ema12_prev <= ema21_prev and ema12_current > ema21_current):
            crossover_data['bullish_cross'] = True
        
        # Bearish crossover: EMA12 crosses below EMA21
        elif (ema12_prev >= ema21_prev and ema12_current < ema21_current):
            crossover_data['bearish_cross'] = True
        
        return crossover_data
    
    def detect_ema99_pullback(self, closes: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> Dict:
        """
        Detect EMA99 pullback/bounce entries
        Logic: Price moves away from EMA99 for 50+ bars, then touches back and reverses
        """
        if len(closes) < self.ema99_period + self.min_separation_bars + 5:
            return {}
        
        ema99 = self.calculate_ema(closes, self.ema99_period)
        if len(ema99) < self.min_separation_bars + 5:
            return {}
        
        current_price = closes[-1]
        prev_price = closes[-2]
        ema99_current = ema99[-1]
        
        pullback_data = {
            'pullback_long': False,
            'pullback_short': False,
            'separation_bars': 0,
            'touch_confirmed': False
        }
        
        # Check if price has been separated from EMA99 for minimum bars
        separation_count = 0
        max_separation = 0
        
        # Count consecutive bars where price was separated from EMA99
        for i in range(2, min(len(closes), self.min_separation_bars + 10)):
            price = closes[-i]
            ema99_price = ema99[-i]
            
            # For bullish pullback: price was below EMA99
            # For bearish pullback: price was above EMA99
            separation_distance = abs(price - ema99_price) / ema99_price
            
            if separation_distance > 0.005:  # 0.5% minimum separation
                separation_count += 1
                max_separation = max(max_separation, separation_distance)
            else:
                break
        
        pullback_data['separation_bars'] = separation_count
        
        # Check if we have enough separation
        if separation_count < self.min_separation_bars:
            return pullback_data
        
        # Check for touch and reversal
        touch_distance = abs(current_price - ema99_current) / ema99_current
        
        if touch_distance <= self.pullback_touch_threshold:  # Price touching EMA99
            pullback_data['touch_confirmed'] = True
            
            # Bullish pullback: Was below EMA99, now touching and reversing up
            if (closes[-10] < ema99[-10] and  # Was below 10 bars ago
                current_price > prev_price and  # Current candle closing higher
                current_price >= ema99_current * 0.998):  # Near or above EMA99
                pullback_data['pullback_long'] = True
            
            # Bearish pullback: Was above EMA99, now touching and reversing down
            elif (closes[-10] > ema99[-10] and  # Was above 10 bars ago
                  current_price < prev_price and  # Current candle closing lower
                  current_price <= ema99_current * 1.002):  # Near or below EMA99
                pullback_data['pullback_short'] = True
        
        return pullback_data
    
    def check_rsi_signals(self, closes: np.ndarray) -> Dict:
        """
        Check for RSI oversold/overbought signals with trend bias
        """
        rsi = self.calculate_rsi(closes, self.rsi_period)
        
        return {
            'rsi': rsi,
            'oversold': rsi <= self.rsi_oversold,
            'overbought': rsi >= self.rsi_overbought
        }
    
    def calculate_rsi(self, closes: np.ndarray, period: int = 14) -> float:
        """Calculate RSI indicator"""
        if len(closes) < period + 1:
            return 50.0
        
        deltas = np.diff(closes[-period-1:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_atr(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
        """Calculate Average True Range (ATR) for dynamic SL/TP"""
        if len(highs) < period + 1:
            return 0.0
        
        # Calculate True Range for each period
        tr_list = []
        for i in range(1, period + 1):
            high_low = highs[-i] - lows[-i]
            high_close = abs(highs[-i] - closes[-i-1])
            low_close = abs(lows[-i] - closes[-i-1])
            tr = max(high_low, high_close, low_close)
            tr_list.append(tr)
        
        # Calculate ATR as average of True Ranges
        atr = np.mean(tr_list)
        return atr
    
    def check_volume_spike(self, volumes: np.ndarray) -> bool:
        """Check if current volume is a spike"""
        if len(volumes) < 20:
            return False
        
        avg_volume = np.mean(volumes[-20:-1])
        current_volume = volumes[-1]
        
        return current_volume > avg_volume * self.volume_spike
    
    def generate_signal(self, symbol: str, candles: List[Dict]) -> Optional[ScalpSignal]:
        """
        Generate scalping signal with EMA99 bias and pullback entries
        Enhanced strategy: EMA12/21 crossovers + EMA99 trend bias + pullback entries
        """
        if len(candles) < max(self.ema21_period, self.ema99_period, self.rsi_period) + 2:
            return None
        
        # Closed-candle evaluation only: drop the most recent (potentially forming) candle
        if len(candles) >= 2:
            eval_candles = candles[:-1]
        else:
            eval_candles = candles

        # Extract price data (from closed candles only)
        highs = np.array([float(c['high']) for c in eval_candles])
        lows = np.array([float(c['low']) for c in eval_candles])
        closes = np.array([float(c['close']) for c in eval_candles])
        volumes = np.array([float(c['volume']) for c in eval_candles])
        
        # Use last closed price for signal calculations
        current_price = closes[-1]
        
        # Calculate ATR for dynamic SL/TP
        atr = self.calculate_atr(highs, lows, closes)
        if atr == 0:
            atr = current_price * 0.002  # Fallback to 0.2% if ATR unavailable
        
        # Get EMA crossover data (includes EMA99 bias)
        ema_data = self.detect_ema_crossover(closes)
        if not ema_data:
            return None
        
        # Get EMA99 pullback signals
        pullback_data = self.detect_ema99_pullback(closes, highs, lows)
        
        # Get RSI signals
        rsi_data = self.check_rsi_signals(closes)
        
        # Check volume
        has_volume = self.check_volume_spike(volumes) if self.filters.require_volume_confirmation else True
        
        signal = None
        
        # Strict EMA99 alignment helpers
        price_above_ema99 = current_price >= ema_data.get('ema99', current_price)
        price_below_ema99 = current_price <= ema_data.get('ema99', current_price)

        # Strategy 1: EMA Crossover Signals (closed-candle only, strict EMA99 alignment)
        if ema_data['bullish_cross'] and ema_data.get('trend_bias') == 'bullish' and price_above_ema99:
            # EMA12 crosses above EMA21 = BUY signal
            # ATR-based dynamic SL/TP
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price - stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio  # Risk-Reward ratio
            take_profit = current_price + take_profit_distance
            
            confidence = 0.6  # Base confidence for EMA crossover
            if has_volume:
                confidence += 0.1
            if ema_data['separation'] > 0.002:  # Strong separation
                confidence += 0.1
            if ema_data['trend_bias'] == 'bullish':  # Trend alignment bonus
                confidence += 0.1
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='EMA_CROSS_BULLISH',
                confidence=min(1.0, confidence),
                reason=f"EMA12 crosses above EMA21 | Bias: {ema_data['trend_bias']}",
                timestamp=datetime.now(),
                ema12=ema_data['ema12'],
                ema21=ema_data['ema21'],
                ema99=ema_data['ema99'],
                ema_separation=ema_data['separation'],
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        elif ema_data['bearish_cross'] and ema_data.get('trend_bias') == 'bearish' and price_below_ema99:
            # EMA12 crosses below EMA21 = SELL signal
            # ATR-based dynamic SL/TP
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price + stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio  # Risk-Reward ratio
            take_profit = current_price - take_profit_distance
            
            confidence = 0.6  # Base confidence for EMA crossover
            if has_volume:
                confidence += 0.1
            if ema_data['separation'] > 0.002:  # Strong separation
                confidence += 0.1
            if ema_data['trend_bias'] == 'bearish':  # Trend alignment bonus
                confidence += 0.1
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='EMA_CROSS_BEARISH',
                confidence=min(1.0, confidence),
                reason=f"EMA12 crosses below EMA21 | Bias: {ema_data['trend_bias']}",
                timestamp=datetime.now(),
                ema12=ema_data['ema12'],
                ema21=ema_data['ema21'],
                ema99=ema_data['ema99'],
                ema_separation=ema_data['separation'],
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        # Strategy 2: EMA99 Pullback Signals
        elif pullback_data and pullback_data.get('pullback_long', False):
            # Bullish pullback: Price was below EMA99 for 50+ bars, now touching and reversing up
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price - stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio
            take_profit = current_price + take_profit_distance
            
            confidence = 0.8  # High confidence for pullback signals
            if has_volume:
                confidence += 0.1
            if pullback_data.get('separation_bars', 0) > 70:  # Long separation = higher confidence
                confidence += 0.1
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='EMA99_PULLBACK_LONG',
                confidence=min(1.0, confidence),
                reason=f"EMA99 pullback LONG | {pullback_data.get('separation_bars', 0)} bars separation",
                timestamp=datetime.now(),
                ema12=ema_data.get('ema12'),
                ema21=ema_data.get('ema21'),
                ema99=ema_data.get('ema99'),
                ema_separation=ema_data.get('separation'),
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        elif pullback_data and pullback_data.get('pullback_short', False):
            # Bearish pullback: Price was above EMA99 for 50+ bars, now touching and reversing down
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price + stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio
            take_profit = current_price - take_profit_distance
            
            confidence = 0.8  # High confidence for pullback signals
            if has_volume:
                confidence += 0.1
            if pullback_data.get('separation_bars', 0) > 70:  # Long separation = higher confidence
                confidence += 0.1
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='EMA99_PULLBACK_SHORT',
                confidence=min(1.0, confidence),
                reason=f"EMA99 pullback SHORT | {pullback_data.get('separation_bars', 0)} bars separation",
                timestamp=datetime.now(),
                ema12=ema_data.get('ema12'),
                ema21=ema_data.get('ema21'),
                ema99=ema_data.get('ema99'),
                ema_separation=ema_data.get('separation'),
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        # Strategy 3: RSI Oversold/Overbought Signals (only with trend bias)
        elif rsi_data['oversold'] and ema_data['trend_bias'] == 'bullish' and price_above_ema99:
            # RSI < 30 = LONG signal
            # ATR-based dynamic SL/TP
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price - stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio  # Risk-Reward ratio
            take_profit = current_price + take_profit_distance
            
            confidence = 0.5  # Lower base confidence for RSI signals
            if has_volume:
                confidence += 0.1
            if rsi_data['rsi'] <= 25:  # Very oversold
                confidence += 0.15
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='RSI_OVERSOLD',
                confidence=min(1.0, confidence),
                reason=f"RSI oversold at {rsi_data['rsi']:.1f}",
                timestamp=datetime.now(),
                ema12=ema_data.get('ema12'),
                ema21=ema_data.get('ema21'),
                ema99=ema_data.get('ema99'),
                ema_separation=ema_data.get('separation'),
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        elif rsi_data['overbought'] and ema_data['trend_bias'] == 'bearish' and price_below_ema99:
            # RSI > 70 = SHORT signal (only with bearish bias)
            # ATR-based dynamic SL/TP
            stop_distance = atr * self.atr_sl_multiplier
            stop_loss = current_price + stop_distance
            take_profit_distance = stop_distance * self.risk_reward_ratio  # Risk-Reward ratio
            take_profit = current_price - take_profit_distance
            
            confidence = 0.5  # Lower base confidence for RSI signals
            if has_volume:
                confidence += 0.1
            if rsi_data['rsi'] >= 75:  # Very overbought
                confidence += 0.15
            
            signal = ScalpSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                signal_type='RSI_OVERBOUGHT',
                confidence=min(1.0, confidence),
                reason=f"RSI overbought at {rsi_data['rsi']:.1f}",
                timestamp=datetime.now(),
                ema12=ema_data.get('ema12'),
                ema21=ema_data.get('ema21'),
                ema99=ema_data.get('ema99'),
                ema_separation=ema_data.get('separation'),
                volume_ratio=(volumes[-1] / np.mean(volumes[-20:-1])) if len(volumes) >= 21 else 1.0,
                rsi=rsi_data['rsi']
            )
        
        return signal
    
    def should_exit_position(self, position: Dict, current_price: float, 
                           entry_time: datetime) -> Tuple[bool, str]:
        """
        Check if position should be exited
        """
        # Time-based exit
        if datetime.now() - entry_time > timedelta(minutes=self.config.max_trade_duration_minutes):
            return True, "Max duration reached"
        
        # Stop loss hit
        if position['direction'] == 'BUY':
            if current_price <= position['stop_loss']:
                return True, "Stop loss hit"
        else:
            if current_price >= position['stop_loss']:
                return True, "Stop loss hit"
        
        # Take profit hit
        if position['direction'] == 'BUY':
            if current_price >= position['take_profit']:
                return True, "Take profit hit"
        else:
            if current_price <= position['take_profit']:
                return True, "Take profit hit"
        
        return False, ""
    
    def update_trailing_stop(self, position: Dict, current_price: float) -> float:
        """
        Update trailing stop loss
        """
        # Check if using trailing stop from risk management config
        use_trailing = False
        activation = 0.002  # Default
        distance = 0.001    # Default
        
        if hasattr(self.full_config, 'risk_management'):
            # Dataclass config
            risk_config = self.full_config.risk_management
            use_trailing = risk_config.use_trailing_stop
            activation = risk_config.trailing_stop_activation
            distance = risk_config.trailing_stop_distance
        elif 'risk_management' in self.full_config:
            # Dict config
            risk_config = self.full_config['risk_management']
            use_trailing = risk_config.get('use_trailing_stop', False)
            activation = risk_config.get('trailing_stop_activation', 0.002)
            distance = risk_config.get('trailing_stop_distance', 0.001)
            
        if not use_trailing:
            return position['stop_loss']
        
        if position['direction'] == 'BUY':
            # Check if price moved enough to activate trailing
            if current_price > position['entry_price'] * (1 + activation):
                new_stop = current_price * (1 - distance)
                return max(new_stop, position['stop_loss'])
        else:
            # For short positions
            if current_price < position['entry_price'] * (1 - activation):
                new_stop = current_price * (1 + distance)
                return min(new_stop, position['stop_loss'])
        
        return position['stop_loss']
