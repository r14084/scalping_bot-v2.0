"""
Scalping Bot Configuration
Based on main bot config structure
"""
import os
import json
from dataclasses import dataclass
from typing import Dict, Any, List
from pathlib import Path
from dotenv import load_dotenv


@dataclass
class ScalpingSettings:
    """EMA Crossover scalping settings with EMA99 bias and ATR-based TP/SL"""
    timeframe: str = "5m"
    lookback_periods: int = 120  # Increased for EMA99 calculations
    ema_short_period: int = 12
    ema_long_period: int = 21
    ema_bias_period: int = 99  # Trend bias filter
    rsi_period: int = 14
    atr_period: int = 14
    atr_sl_multiplier: float = 1.5  # Stop loss = ATR * multiplier
    risk_reward_ratio: float = 2.0  # Take profit = Stop loss distance * ratio
    min_separation_bars: int = 50  # Min bars away from EMA99 for pullback
    pullback_touch_threshold: float = 0.002  # 0.2% touch tolerance for EMA99
    volume_spike_multiplier: float = 1.5
    quick_profit_target: float = 0.005  # Fallback if ATR not available
    tight_stop_loss: float = 0.0025  # Fallback if ATR not available
    max_trade_duration_minutes: int = 60
    cooldown_after_loss_seconds: int = 300
    min_price_movement: float = 0.001


@dataclass
class ScalpRiskManagement:
    """Risk management for scalping"""
    max_risk_per_trade: float = 0.01
    max_concurrent_positions: int = 5
    daily_loss_limit: float = 0.05
    max_position_size_usd: float = 200.0
    min_account_balance: float = 100.0
    max_account_exposure: float = 0.30
    leverage: int = 10
    margin_per_trade_usd: float = 10.0
    use_trailing_stop: bool = True
    trailing_stop_activation: float = 0.002
    trailing_stop_distance: float = 0.001


@dataclass
class SignalFilters:
    """Signal filtering configuration for EMA crossover strategy"""
    require_ema_crossover: bool = True
    require_rsi_signals: bool = True
    require_volume_confirmation: bool = False
    min_rsi: int = 20
    max_rsi: int = 80
    avoid_overbought_oversold: bool = False
    min_atr: float = 0.0010
    max_spread_percentage: float = 0.001


@dataclass
class ExecutionSettings:
    """Trade execution settings"""
    order_type: str = "LIMIT"
    post_only: bool = True
    time_in_force: str = "IOC"
    slippage_tolerance: float = 0.0005
    retry_attempts: int = 2
    timeout_seconds: int = 5
    cancel_unfilled_after_seconds: int = 3
    use_reduce_only: bool = True


@dataclass
class MonitoringSettings:
    """Monitoring and logging"""
    log_level: str = "INFO"
    log_file: str = "logs/scalp_bot.log"
    update_interval_seconds: int = 1
    display_pnl_realtime: bool = True
    alert_on_trade: bool = True
    performance_db: str = "scalp_performance.db"


@dataclass
class ScalpBotConfig:
    """Main scalping bot configuration"""
    # API Configuration
    bot_name: str = "ScalpingBot"
    api_key: str = ""
    api_secret: str = ""
    testnet: bool = False
    enabled: bool = True
    
    # Component configs
    scalping_settings: ScalpingSettings = None
    risk_management: ScalpRiskManagement = None
    signal_filters: SignalFilters = None
    execution: ExecutionSettings = None
    monitoring: MonitoringSettings = None
    
    # Trading pairs
    trading_pairs: List[str] = None
    
    def __post_init__(self):
        # Load environment variables
        self._load_env_vars()
        
        # Initialize sub-configs if None
        if self.scalping_settings is None:
            self.scalping_settings = ScalpingSettings()
        if self.risk_management is None:
            self.risk_management = ScalpRiskManagement()
        if self.signal_filters is None:
            self.signal_filters = SignalFilters()
        if self.execution is None:
            self.execution = ExecutionSettings()
        if self.monitoring is None:
            self.monitoring = MonitoringSettings()
        if self.trading_pairs is None:
            self.trading_pairs = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
    
    def _load_env_vars(self):
        """Load environment variables from .env file"""
        # Try to find .env file in project root
        project_root = Path(__file__).parent.parent
        env_file = project_root / '.env'
        
        if env_file.exists():
            load_dotenv(env_file)
            print(f"✅ Loaded environment variables from {env_file}")
        else:
            load_dotenv()
        
        # Load API keys from environment
        self.api_key = os.getenv('BINANCE_API_KEY', self.api_key)
        self.api_secret = os.getenv('BINANCE_API_SECRET', self.api_secret)
        
        # Load testnet setting
        testnet_env = os.getenv('BINANCE_TESTNET')
        if testnet_env is not None:
            self.testnet = testnet_env.lower() in ('true', '1', 'yes')
    
    @classmethod
    def from_file(cls, config_path: str = 'scalp_bot-v2/scalp_config.json') -> 'ScalpBotConfig':
        """Load configuration from JSON file"""
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
                return cls.from_dict(config_dict)
        return cls()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ScalpBotConfig':
        """Create config from dictionary"""
        # Parse nested configs
        nested_configs = {
            'scalping_settings': ScalpingSettings,
            'risk_management': ScalpRiskManagement,
            'signal_filters': SignalFilters,
            'execution': ExecutionSettings,
            'monitoring': MonitoringSettings
        }
        
        for key, config_class in nested_configs.items():
            if key in config_dict and isinstance(config_dict[key], dict):
                config_dict[key] = config_class(**config_dict[key])
        
        return cls(**config_dict)
    
    def validate(self) -> List[str]:
        """Validate configuration"""
        errors = []
        
        # Check API keys for live trading
        if not self.testnet:
            if not self.api_key or not self.api_secret:
                errors.append("API keys required for live trading (check .env file)")
        
        # Validate risk parameters
        if self.risk_management.max_risk_per_trade > 0.05:
            errors.append("Max risk per trade > 5% is dangerous for scalping")
        
        if self.risk_management.leverage > 50:
            errors.append("Leverage > 50x is extremely risky")
        
        if self.risk_management.daily_loss_limit > 0.1:
            errors.append("Daily loss limit > 10% is too high for scalping")
        
        return errors


def create_scalp_config(config_path: str = 'scalp_bot-v2/scalp_config.json') -> ScalpBotConfig:
    """Create or load scalping bot configuration"""
    if os.path.exists(config_path):
        return ScalpBotConfig.from_file(config_path)
    else:
        # Create new config with safe defaults
        config = ScalpBotConfig()
        config.testnet = True  # Start with testnet
        return config


if __name__ == "__main__":
    # Test configuration
    config = create_scalp_config()
    errors = config.validate()
    
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("✅ Configuration is valid")
        print(f"Bot name: {config.bot_name}")
        print(f"Testnet: {config.testnet}")
        print(f"Leverage: {config.risk_management.leverage}x")
        print(f"Risk per trade: {config.risk_management.max_risk_per_trade * 100}%")