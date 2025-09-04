"""
Scalping Bot State Management
Handles persistent storage of bot state, positions, and ML training data
"""
import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging
from dataclasses import dataclass, asdict
import pickle


@dataclass
class BotState:
    """Bot state for persistence"""
    last_run: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    total_pnl: float
    positions: Dict[str, Any]
    last_signals: Dict[str, Any]
    daily_stats: Dict[str, Any]
    ml_training_data: List[Dict]
    

class StateManager:
    """
    Manages persistent state for scalping bot
    """
    
    def __init__(self, state_file: str = 'scalp_bot-v2/bot_state.json',
                 ml_data_file: str = 'scalp_bot-v2/ml_training_data.pkl'):
        self.state_file = state_file
        self.ml_data_file = ml_data_file
        self.logger = logging.getLogger(__name__)
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(state_file), exist_ok=True)
        os.makedirs(os.path.dirname(ml_data_file), exist_ok=True)
        
        # Load existing state
        self.state = self.load_state()
        self.ml_data = self.load_ml_data()
        
        # Final guard: ensure state is always a dict with required keys
        if not isinstance(self.state, dict):
            self.logger.warning("State file contained invalid structure; resetting to default state")
            self.state = self.get_default_state()
        else:
            self._normalize_state(self.state)

    def _normalize_state(self, state: Dict[str, Any]):
        """Ensure the state dict has all expected keys and correct types."""
        try:
            state.setdefault('last_run', datetime.now().isoformat())
            state.setdefault('bot_start_time', datetime.now().isoformat())
            # Numeric counters
            for k, default in [
                ('total_trades', 0),
                ('winning_trades', 0),
                ('losing_trades', 0),
                ('total_pnl', 0.0),
            ]:
                if not isinstance(state.get(k), (int, float)):
                    state[k] = default
            # Mapping containers
            for k in ['positions', 'last_signals', 'daily_stats']:
                if not isinstance(state.get(k), dict):
                    state[k] = {}
        except Exception as e:
            self.logger.error(f"Error normalizing state: {e}")

    def load_state(self) -> Dict[str, Any]:
        """Load bot state from file"""
        try:
            if os.path.exists(self.state_file):
                # Read file content first to handle empty/whitespace files
                with open(self.state_file, 'r') as f:
                    raw = f.read().strip()
                if not raw:
                    self.logger.warning(f"State file {self.state_file} was empty; using default state")
                    return self.get_default_state()

                # Parse JSON and validate type
                state = json.loads(raw)
                self.logger.info(f"Loaded bot state from {self.state_file}")

                if not isinstance(state, dict):
                    self.logger.warning(
                        f"Invalid state format ({type(state).__name__}); expected object. Using default state."
                    )
                    return self.get_default_state()

                # Normalize and summarize
                self._normalize_state(state)
                self.logger.info(f"  Previous run: {state.get('last_run', 'Unknown')}")
                self.logger.info(f"  Total trades: {state.get('total_trades', 0)}")
                self.logger.info(f"  Total P&L: ${state.get('total_pnl', 0):.2f}")
                self.logger.info(f"  Open positions: {len(state.get('positions', {}))}")
                return state
            else:
                self.logger.info("No previous state found, starting fresh")
                return self.get_default_state()
                
        except Exception as e:
            self.logger.error(f"Error loading state: {e}")
            return self.get_default_state()
    
    def save_state(self, state: Dict[str, Any] = None):
        """Save bot state to file"""
        try:
            if state:
                self.state = state
                
            # Update last run time
            # Ensure dict and normalize before saving
            if not isinstance(self.state, dict):
                self.state = self.get_default_state()
            self._normalize_state(self.state)
            self.state['last_run'] = datetime.now().isoformat()
            
            with open(self.state_file, 'w') as f:
                json.dump(self.state, f, indent=2, default=str)
                
            self.logger.debug(f"Saved bot state to {self.state_file}")
            
        except Exception as e:
            self.logger.error(f"Error saving state: {e}")
    
    def load_ml_data(self) -> List[Dict]:
        """Load ML training data from file"""
        try:
            if os.path.exists(self.ml_data_file):
                with open(self.ml_data_file, 'rb') as f:
                    ml_data = pickle.load(f)
                    self.logger.info(f"Loaded {len(ml_data)} ML training samples")
                    return ml_data
            else:
                self.logger.info("No ML training data found")
                return []
                
        except Exception as e:
            self.logger.error(f"Error loading ML data: {e}")
            return []
    
    def save_ml_data(self, ml_data: List[Dict] = None):
        """Save ML training data to file"""
        try:
            if ml_data is not None:
                self.ml_data = ml_data
                
            with open(self.ml_data_file, 'wb') as f:
                pickle.dump(self.ml_data, f)
                
            self.logger.debug(f"Saved {len(self.ml_data)} ML training samples")
            
        except Exception as e:
            self.logger.error(f"Error saving ML data: {e}")
    
    def append_ml_sample(self, sample: Dict):
        """Add a new ML training sample"""
        self.ml_data.append(sample)
        
        # Save periodically (every 10 samples)
        if len(self.ml_data) % 10 == 0:
            self.save_ml_data()
    
    def get_default_state(self) -> Dict[str, Any]:
        """Get default initial state"""
        return {
            'last_run': datetime.now().isoformat(),
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_pnl': 0.0,
            'positions': {},
            'last_signals': {},
            'daily_stats': {},
            'bot_start_time': datetime.now().isoformat()
        }
    
    def update_trade_stats(self, pnl: float, is_win: bool):
        """Update trade statistics"""
        self.state['total_trades'] += 1
        
        if is_win:
            self.state['winning_trades'] += 1
        else:
            self.state['losing_trades'] += 1
            
        self.state['total_pnl'] += pnl
        
        # Update daily stats
        today = datetime.now().strftime('%Y-%m-%d')
        if today not in self.state['daily_stats']:
            self.state['daily_stats'][today] = {
                'trades': 0,
                'wins': 0,
                'losses': 0,
                'pnl': 0.0
            }
        
        self.state['daily_stats'][today]['trades'] += 1
        self.state['daily_stats'][today]['wins'] += 1 if is_win else 0
        self.state['daily_stats'][today]['losses'] += 0 if is_win else 1
        self.state['daily_stats'][today]['pnl'] += pnl
        
        # Save immediately after trade
        self.save_state()
    
    def save_positions(self, positions: Dict[str, Any]):
        """Save current open positions"""
        self.state['positions'] = positions
        self.save_state()
    
    def get_positions(self) -> Dict[str, Any]:
        """Get saved positions"""
        if isinstance(self.state, dict):
            positions = self.state.get('positions', {})
            return positions if isinstance(positions, dict) else {}
        return {}
    
    def save_last_signal(self, symbol: str, signal: Any):
        """Save last signal for a symbol"""
        if 'last_signals' not in self.state:
            self.state['last_signals'] = {}
            
        self.state['last_signals'][symbol] = {
            'timestamp': datetime.now().isoformat(),
            'signal_type': getattr(signal, 'signal_type', 'unknown'),
            'direction': getattr(signal, 'direction', 'unknown'),
            'entry_price': getattr(signal, 'entry_price', 0),
            'confidence': getattr(signal, 'confidence', 0)
        }
        
        # Keep only last 20 signals
        if len(self.state['last_signals']) > 20:
            # Remove oldest signal
            oldest = min(self.state['last_signals'].items(), 
                        key=lambda x: x[1]['timestamp'])
            del self.state['last_signals'][oldest[0]]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get bot statistics"""
        if not isinstance(self.state, dict):
            # In case state was corrupted midway, provide safe defaults
            total_trades = 0
            winning_trades = 0
            losing_trades = 0
            total_pnl = 0.0
            daily_stats = {}
            last_run = 'Never'
        else:
            total_trades = self.state.get('total_trades', 0)
            winning_trades = self.state.get('winning_trades', 0)
            losing_trades = self.state.get('losing_trades', 0)
            total_pnl = self.state.get('total_pnl', 0)
            daily_stats = self.state.get('daily_stats', {})
            last_run = self.state.get('last_run', 'Never')
        
        win_rate = 0
        if total_trades > 0:
            win_rate = (winning_trades / total_trades) * 100
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'daily_stats': daily_stats,
            'ml_samples': len(self.ml_data),
            'last_run': last_run
        }
    
    def clear_old_data(self, days_to_keep: int = 30):
        """Clear old daily stats and signals"""
        from datetime import timedelta
        
        cutoff_date = (datetime.now() - timedelta(days=days_to_keep)).strftime('%Y-%m-%d')
        
        # Clear old daily stats
        if 'daily_stats' in self.state:
            old_dates = [date for date in self.state['daily_stats'] 
                        if date < cutoff_date]
            for date in old_dates:
                del self.state['daily_stats'][date]
                
        self.logger.info(f"Cleared data older than {days_to_keep} days")
        self.save_state()
