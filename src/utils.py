import os
import json
import logging
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import pandas as pd


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """
    Set up logging configuration based on config settings.
    
    Args:
        config: Configuration dictionary containing logging settings
        
    Returns:
        Configured logger instance
    """
    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO').upper())
    
    # Create logs directory if it doesn't exist
    log_file = log_config.get('file', 'logs/app.log')
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: str = "config/config.json") -> Dict[str, Any]:
    """
    Load configuration from JSON file and override with environment variables.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Configuration dictionary with environment variable overrides
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file has invalid JSON
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Override API keys from environment variables if present
    api_key = os.environ.get('BINANCE_API_KEY')
    api_secret = os.environ.get('BINANCE_API_SECRET')
    
    if api_key:
        config['binance']['api_key'] = api_key
        logging.getLogger(__name__).info("Using API key from environment variable")
    
    if api_secret:
        config['binance']['api_secret'] = api_secret
        logging.getLogger(__name__).info("Using API secret from environment variable")
    
    # Allow testnet override from environment
    testnet = os.environ.get('BINANCE_TESTNET')
    if testnet is not None:
        config['binance']['testnet'] = testnet.lower() in ('true', '1', 'yes')
        logging.getLogger(__name__).info(f"Using testnet setting from environment: {config['binance']['testnet']}")
    
    return config


def load_trading_pairs(pairs_file: str = "config/trading_pairs.md") -> List[str]:
    """
    Load trading pairs from markdown file.
    
    Args:
        pairs_file: Path to the trading pairs markdown file
        
    Returns:
        List of trading pair symbols
        
    Raises:
        FileNotFoundError: If pairs file doesn't exist
    """
    if not os.path.exists(pairs_file):
        raise FileNotFoundError(f"Trading pairs file not found: {pairs_file}")
    
    pairs = []
    with open(pairs_file, 'r') as f:
        content = f.read()
        # Extract pairs using regex to find lines starting with "- "
        # Allow digits as some futures symbols include prefixes like 1000FLOKIUSDT
        pattern = r'^- ([A-Z0-9]+USDT)$'
        matches = re.findall(pattern, content, re.MULTILINE)
        pairs.extend(matches)
    
    return pairs


def validate_symbol(symbol: str) -> bool:
    """
    Validate if a trading pair symbol is properly formatted.
    
    Args:
        symbol: Trading pair symbol (e.g., BTCUSDT)
        
    Returns:
        True if symbol is valid, False otherwise
    """
    pattern = r'^[A-Z]+USDT$'
    return bool(re.match(pattern, symbol))


def get_timestamp() -> str:
    """
    Get current timestamp in ISO format with UTC timezone.
    
    Returns:
        ISO formatted timestamp string
    """
    return datetime.now(timezone.utc).isoformat()


def timestamp_to_datetime(timestamp: Union[int, float, str]) -> datetime:
    """
    Convert various timestamp formats to datetime object.
    
    Args:
        timestamp: Timestamp in milliseconds, seconds, or ISO string format
        
    Returns:
        Datetime object in UTC timezone
    """
    if isinstance(timestamp, str):
        return datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    elif isinstance(timestamp, (int, float)):
        # Handle both milliseconds and seconds timestamps
        if timestamp > 1e10:  # Likely milliseconds
            timestamp = timestamp / 1000
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    else:
        raise ValueError(f"Unsupported timestamp format: {type(timestamp)}")


def ensure_directory_exists(file_path: str) -> None:
    """
    Ensure that the directory for a file path exists.
    
    Args:
        file_path: File path to check
    """
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def safe_float(value: Any, default: float = 0.0) -> float:
    """
    Safely convert a value to float with a default fallback.
    
    Args:
        value: Value to convert
        default: Default value if conversion fails
        
    Returns:
        Float value or default
    """
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """
    Safely convert a value to int with a default fallback.
    
    Args:
        value: Value to convert
        default: Default value if conversion fails
        
    Returns:
        Integer value or default
    """
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def format_volume(volume: float) -> str:
    """
    Format volume for display with appropriate units.
    
    Args:
        volume: Volume value
        
    Returns:
        Formatted volume string
    """
    if volume >= 1e9:
        return f"{volume/1e9:.2f}B"
    elif volume >= 1e6:
        return f"{volume/1e6:.2f}M"
    elif volume >= 1e3:
        return f"{volume/1e3:.2f}K"
    else:
        return f"{volume:.2f}"


def format_price(price: float, decimals: int = 2) -> str:
    """
    Format price for display with appropriate decimal places.
    
    Args:
        price: Price value
        decimals: Number of decimal places
        
    Returns:
        Formatted price string
    """
    return f"{price:.{decimals}f}"


def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """
    Calculate percentage change between two values.
    
    Args:
        old_value: Original value
        new_value: New value
        
    Returns:
        Percentage change
    """
    if old_value == 0:
        return 0.0
    return ((new_value - old_value) / old_value) * 100


def get_file_size(file_path: str) -> int:
    """
    Get file size in bytes.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File size in bytes, 0 if file doesn't exist
    """
    try:
        return os.path.getsize(file_path)
    except FileNotFoundError:
        return 0


def get_file_size_mb(file_path: str) -> float:
    """
    Get file size in megabytes.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File size in MB
    """
    return get_file_size(file_path) / (1024 * 1024)


def clean_data_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean data dictionary by removing None values and converting to appropriate types.
    
    Args:
        data: Data dictionary to clean
        
    Returns:
        Cleaned data dictionary
    """
    cleaned = {}
    for key, value in data.items():
        if value is not None:
            if isinstance(value, dict):
                cleaned[key] = clean_data_dict(value)
            elif isinstance(value, (int, float)) and pd.isna(value):
                continue
            else:
                cleaned[key] = value
    return cleaned


def create_backup_filename(original_path: str) -> str:
    """
    Create a backup filename with timestamp.
    
    Args:
        original_path: Original file path
        
    Returns:
        Backup filename
    """
    path = Path(original_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(path.parent / f"{path.stem}_{timestamp}_backup{path.suffix}")


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary structure.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if configuration is valid
    """
    required_sections = ['binance', 'timeframes', 'data', 'indicators', 'logging']
    
    for section in required_sections:
        if section not in config:
            return False
    
    # Validate binance section
    binance_config = config.get('binance', {})
    if 'testnet' not in binance_config or 'base_url' not in binance_config:
        return False
    
    # Validate timeframes
    timeframes = config.get('timeframes', {}).get('enabled', [])
    if not timeframes:
        return False
    
    return True


def exponential_backoff(attempt: int, base_delay: float = 1.0, max_delay: float = 60.0) -> float:
    """
    Calculate exponential backoff delay.
    
    Args:
        attempt: Attempt number (starting from 0)
        base_delay: Base delay in seconds
        max_delay: Maximum delay in seconds
        
    Returns:
        Delay in seconds
    """
    delay = base_delay * (2 ** attempt)
    return min(delay, max_delay)
