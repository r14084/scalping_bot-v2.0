import asyncio
import logging
import json
import websocket
import threading
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime, timezone
import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException
import time
try:
    from .utils import exponential_backoff, safe_float, timestamp_to_datetime
except ImportError:
    from utils import exponential_backoff, safe_float, timestamp_to_datetime


class BinanceWebSocketClient:
    """
    WebSocket client for real-time Binance Futures data.
    """
    
    def __init__(self, symbols: List[str], on_message: Callable[[Dict], None], testnet: bool = True):
        """
        Initialize WebSocket client.
        
        Args:
            symbols: List of trading symbols to subscribe to
            on_message: Callback function for handling messages
            testnet: Whether to use testnet
        """
        self.symbols = [s.lower() for s in symbols]
        self.on_message = on_message
        self.testnet = testnet
        self.ws = None
        self.ws_thread = None
        self.is_running = False
        self.logger = logging.getLogger(__name__)
        
        # WebSocket URL based on testnet setting - use combined stream format
        if testnet:
            # Create combined stream URL for testnet
            stream_names = [f"{symbol.lower()}@ticker" for symbol in self.symbols]
            streams = "/".join(stream_names)
            self.ws_url = f"wss://stream.binancefuture.com/stream?streams={streams}"
        else:
            # Create combined stream URL for mainnet  
            stream_names = [f"{symbol.lower()}@ticker" for symbol in self.symbols]
            streams = "/".join(stream_names)
            self.ws_url = f"wss://fstream.binance.com/stream?streams={streams}"
    
    def _on_ws_message(self, ws, message):
        """Handle incoming WebSocket message."""
        try:
            data = json.loads(message)
            if 'stream' in data and 'data' in data:
                # Combined stream format
                self.on_message(data['data'])
            elif 's' in data:
                # Direct ticker format
                self.on_message(data)
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse WebSocket message: {e}")
        except Exception as e:
            self.logger.error(f"Error processing WebSocket message: {e}")
    
    def _on_ws_error(self, ws, error):
        """Handle WebSocket error."""
        self.logger.error(f"WebSocket error: {error}")
    
    def _on_ws_close(self, ws, close_status_code, close_msg):
        """Handle WebSocket close."""
        self.logger.info("WebSocket connection closed")
        self.is_running = False
    
    def _on_ws_open(self, ws):
        """Handle WebSocket open."""
        self.logger.info("WebSocket connection opened")
        # No subscription needed - streams are specified in URL
    
    def start(self):
        """Start WebSocket connection."""
        if self.is_running:
            self.logger.warning("WebSocket is already running")
            return
        
        self.is_running = True
        
        # Create WebSocket connection
        self.ws = websocket.WebSocketApp(
            self.ws_url,
            on_message=self._on_ws_message,
            on_error=self._on_ws_error,
            on_close=self._on_ws_close,
            on_open=self._on_ws_open
        )
        
        # Start WebSocket in a separate thread
        self.ws_thread = threading.Thread(target=self.ws.run_forever)
        self.ws_thread.daemon = True
        self.ws_thread.start()
        
        self.logger.info("WebSocket client started")
    
    def stop(self):
        """Stop WebSocket connection."""
        if not self.is_running:
            return
        
        self.is_running = False
        if self.ws:
            self.ws.close()
        
        if self.ws_thread and self.ws_thread.is_alive():
            self.ws_thread.join(timeout=5)
        
        self.logger.info("WebSocket client stopped")


class BinanceFuturesClient:
    """
    Binance Futures API client wrapper with rate limiting and error handling.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Binance Futures client.
        
        Args:
            config: Configuration dictionary containing API settings
        """
        self.config = config
        self.binance_config = config.get('binance', {})
        self.logger = logging.getLogger(__name__)
        
        # Initialize Binance client
        api_key = self.binance_config.get('api_key', '')
        api_secret = self.binance_config.get('api_secret', '')
        testnet = self.binance_config.get('testnet', True)
        
        if testnet:
            self.client = Client(api_key, api_secret, testnet=True)
            self.logger.info("Initialized Binance client for testnet")
        else:
            self.client = Client(api_key, api_secret)
            self.logger.info("Initialized Binance client for mainnet")
        
        # Rate limiting
        self.last_request_time = 0
        self.request_interval = 0.1  # 100ms between requests
        
        # WebSocket client
        self.ws_client = None
        self.ws_callbacks = {}
    
    def _rate_limit(self):
        """Apply rate limiting between requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.request_interval:
            time.sleep(self.request_interval - time_since_last)
        self.last_request_time = time.time()
    
    def _make_request(self, func, *args, max_retries: int = 3, **kwargs):
        """
        Make API request with retry logic and error handling.
        
        Args:
            func: Function to call
            max_retries: Maximum number of retries
            *args, **kwargs: Arguments to pass to the function
            
        Returns:
            Function result or None if failed
        """
        self._rate_limit()
        
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            
            except BinanceAPIException as e:
                self.logger.error(f"Binance API error (attempt {attempt + 1}): {e}")
                if e.code == -1121:  # Invalid symbol
                    self.logger.error(f"Invalid symbol error: {e}")
                    return None
                elif e.code == -1003:  # Rate limit exceeded
                    delay = exponential_backoff(attempt, base_delay=1.0, max_delay=60.0)
                    self.logger.warning(f"Rate limit exceeded, waiting {delay} seconds")
                    time.sleep(delay)
                elif attempt == max_retries - 1:
                    self.logger.error(f"Failed after {max_retries} attempts: {e}")
                    return None
                else:
                    delay = exponential_backoff(attempt)
                    time.sleep(delay)
            
            except Exception as e:
                self.logger.error(f"Unexpected error (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                delay = exponential_backoff(attempt)
                time.sleep(delay)
        
        return None
    
    def test_connection(self) -> bool:
        """
        Test connection to Binance API.
        
        Returns:
            True if connection is successful, False otherwise
        """
        try:
            result = self._make_request(self.client.futures_ping)
            if result is not None:
                self.logger.info("Successfully connected to Binance Futures API")
                return True
            else:
                self.logger.error("Failed to connect to Binance Futures API")
                return False
        except Exception as e:
            self.logger.error(f"Connection test failed: {e}")
            return False
    
    def get_exchange_info(self) -> Optional[Dict]:
        """
        Get exchange information including available symbols.
        
        Returns:
            Exchange info dictionary or None if failed
        """
        return self._make_request(self.client.futures_exchange_info)
    
    def validate_symbols(self, symbols: List[str]) -> List[str]:
        """
        Validate trading symbols against exchange info.
        
        Args:
            symbols: List of symbols to validate
            
        Returns:
            List of valid symbols
        """
        exchange_info = self.get_exchange_info()
        if not exchange_info:
            self.logger.error("Could not fetch exchange info for symbol validation")
            return symbols
        
        available_symbols = {s['symbol'] for s in exchange_info.get('symbols', [])}
        valid_symbols = []
        
        for symbol in symbols:
            if symbol in available_symbols:
                valid_symbols.append(symbol)
            else:
                self.logger.warning(f"Symbol {symbol} is not available on the exchange")
        
        self.logger.info(f"Validated {len(valid_symbols)} out of {len(symbols)} symbols")
        return valid_symbols
    
    def get_historical_klines(self, symbol: str, interval: str, start_time: Optional[str] = None, 
                             end_time: Optional[str] = None, limit: int = 1000) -> Optional[List]:
        """
        Get historical kline/candlestick data.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '5m', '1h', '1d')
            start_time: Start time for data retrieval
            end_time: End time for data retrieval
            limit: Maximum number of klines to retrieve (max 1500)
            
        Returns:
            List of klines or None if failed
        """
        try:
            klines = self._make_request(
                self.client.futures_klines,
                symbol=symbol,
                interval=interval,
                startTime=start_time,
                endTime=end_time,
                limit=min(limit, 1500)  # Binance limit
            )
            
            if klines:
                self.logger.debug(f"Retrieved {len(klines)} klines for {symbol}")
            
            return klines
        
        except Exception as e:
            self.logger.error(f"Failed to get historical klines for {symbol}: {e}")
            return None
    
    def klines_to_dataframe(self, klines: List) -> pd.DataFrame:
        """
        Convert klines data to pandas DataFrame.
        
        Args:
            klines: Raw klines data from Binance API
            
        Returns:
            DataFrame with OHLCV data
        """
        if not klines:
            return pd.DataFrame()
        
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])
        
        # Convert to appropriate data types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Convert timestamps
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms', utc=True)
        
        # Keep only essential columns
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def get_24hr_ticker(self, symbol: str) -> Optional[Dict]:
        """
        Get 24hr ticker price change statistics.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Ticker data dictionary or None if failed
        """
        return self._make_request(self.client.futures_ticker, symbol=symbol)
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """
        Get current price for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Current price or None if failed
        """
        ticker = self.get_24hr_ticker(symbol)
        if ticker and 'lastPrice' in ticker:
            return safe_float(ticker['lastPrice'])
        return None
    
    def start_websocket(self, symbols: List[str], callback: Callable[[Dict], None]):
        """
        Start WebSocket connection for real-time data.
        
        Args:
            symbols: List of symbols to subscribe to
            callback: Callback function for handling real-time data
        """
        if self.ws_client:
            self.logger.warning("WebSocket is already running")
            return
        
        self.ws_client = BinanceWebSocketClient(
            symbols=symbols,
            on_message=callback,
            testnet=self.binance_config.get('testnet', True)
        )
        
        self.ws_client.start()
    
    def stop_websocket(self):
        """Stop WebSocket connection."""
        if self.ws_client:
            self.ws_client.stop()
            self.ws_client = None
    
    def get_account_info(self) -> Optional[Dict]:
        """
        Get futures account information.
        
        Returns:
            Account info dictionary or None if failed
        """
        if not self.binance_config.get('api_key') or not self.binance_config.get('api_secret'):
            self.logger.warning("API key and secret required for account info")
            return None
        
        return self._make_request(self.client.futures_account)
    
    def get_position_info(self, symbol: Optional[str] = None) -> Optional[List[Dict]]:
        """
        Get position information.
        
        Args:
            symbol: Optional symbol to filter positions
            
        Returns:
            List of position dictionaries or None if failed
        """
        if not self.binance_config.get('api_key') or not self.binance_config.get('api_secret'):
            self.logger.warning("API key and secret required for position info")
            return None
        
        return self._make_request(self.client.futures_position_information, symbol=symbol)
    
    def get_server_time(self) -> Optional[int]:
        """
        Get server time from Binance.
        
        Returns:
            Server timestamp in milliseconds or None if failed
        """
        result = self._make_request(self.client.get_server_time)
        if result and 'serverTime' in result:
            return result['serverTime']
        return None
    
    def close(self):
        """Clean up resources."""
        self.stop_websocket()
        self.logger.info("Binance client closed")