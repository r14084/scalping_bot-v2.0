"""
EMA Crossover Scalping Bot V2
Specialized for EMA12/EMA21 crossovers and RSI signals on 5m timeframe
"""
import asyncio
import logging
import json
import sys
import os
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import traceback
import signal

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from current directory (scalp_bot-v2) explicitly
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from scalp_strategy import ScalpingStrategy, ScalpSignal
from scalp_ai import ScalpAI
from scalp_config import ScalpBotConfig, create_scalp_config
from scalp_state import StateManager
from src.binance_client import BinanceFuturesClient
from src.utils import load_config


class ScalpingBot:
    """
    EMA Crossover scalping bot for 5-minute timeframe trading
    """
    
    def __init__(self, config_path: str = 'scalp_bot-v2/scalp_config.json'):
        # Keep a reference to the provided config path
        self.config_path = config_path
        # Load configuration using proper config class
        if os.path.exists(config_path):
            # Security enforcement: refuse inline API keys in JSON config
            try:
                with open(config_path, 'r') as f:
                    raw_cfg = json.load(f)
                inline_key = str(raw_cfg.get('api_key', '') or '').strip()
                inline_secret = str(raw_cfg.get('api_secret', '') or '').strip()
                if inline_key or inline_secret:
                    raise ValueError(
                        "API keys must be supplied via environment (.env). "
                        "Remove api_key/api_secret from config JSON before running."
                    )
            except ValueError:
                raise
            except Exception:
                # On malformed config we let the later loader surface the error
                pass

            self.config = ScalpBotConfig.from_file(config_path)
        else:
            self.config = create_scalp_config()
        
        # Validate configuration
        errors = self.config.validate()
        if errors:
            print("Configuration errors:")
            for error in errors:
                print(f"  - {error}")
            raise ValueError("Invalid configuration")
        
        self.setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Initialize state manager for persistence
        self.state_manager = StateManager()
        
        # Initialize components
        self.binance_client = None
        self.strategy = None
        self.ai_analyzer = ScalpAI(state_manager=self.state_manager)
        
        # Bot state - restore from saved state
        self.is_running = False
        self.positions = self.state_manager.get_positions()  # Restore saved positions
        self.pending_limit_orders = {}  # Track unfilled LIMIT orders
        self.last_signal_time = {}  # symbol -> datetime
        self.trade_count = 0
        self.daily_pnl = 0.0
        self.last_prices = {}  # symbol -> price
        
        # Performance tracking - restore from state
        saved_stats = self.state_manager.get_statistics()
        self.start_time = datetime.now()
        self.trades_executed = saved_stats.get('total_trades', 0)
        self.winning_trades = saved_stats.get('winning_trades', 0)
        self.losing_trades = saved_stats.get('losing_trades', 0)
        
        # Display restored state info
        if self.positions:
            self.logger.info(f"📦 Restored {len(self.positions)} open positions from previous session")
        if self.trades_executed > 0:
            self.logger.info(f"📊 Restored stats: {self.trades_executed} trades, {self.winning_trades} wins, {self.losing_trades} losses")
        
    def setup_logging(self):
        """Setup logging for scalping bot"""
        log_level = getattr(logging, self.config.monitoring.log_level)
        
        # Create logs directory
        os.makedirs('logs', exist_ok=True)
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.monitoring.log_file),
                logging.StreamHandler()
            ]
        )
    
    async def initialize(self):
        """Initialize bot components"""
        try:
            # Load tracker config for Binance client
            tracker_config = load_config()
            
            # Override with scalp bot settings
            tracker_config['binance']['api_key'] = self.config.api_key
            tracker_config['binance']['api_secret'] = self.config.api_secret
            tracker_config['binance']['testnet'] = self.config.testnet
            
            self.binance_client = BinanceFuturesClient(tracker_config)
            
            # Test connection
            if not self.binance_client.test_connection():
                raise Exception("Failed to connect to Binance API")
            
            # Initialize strategy with config
            self.strategy = ScalpingStrategy(self.config)
            
            # Set leverage for all pairs
            for symbol in self.config.trading_pairs:
                try:
                    leverage = self.config.risk_management.leverage
                    self.binance_client.client.futures_change_leverage(
                        symbol=symbol, 
                        leverage=leverage
                    )
                    self.logger.info(f"Set {leverage}x leverage for {symbol}")
                except Exception as e:
                    self.logger.warning(f"Failed to set leverage for {symbol}: {e}")
            
            self.logger.info("✅ Scalping bot initialized successfully")
            
            # Get exchange info for proper price/quantity formatting
            try:
                self.exchange_info = self.binance_client.client.futures_exchange_info()
                self.symbol_info = {}
                for symbol_data in self.exchange_info.get('symbols', []):
                    symbol = symbol_data['symbol']
                    if symbol in self.config.trading_pairs:
                        self.symbol_info[symbol] = symbol_data
                        self.logger.debug(f"Loaded symbol info for {symbol}")
            except Exception as e:
                self.logger.warning(f"Failed to load exchange info: {e}")
                self.exchange_info = None
                self.symbol_info = {}
            
        except Exception as e:
            self.logger.error(f"Failed to initialize bot: {e}")
            raise
    
    async def sync_live_positions(self):
        """Sync bot state with live Binance positions (only for bot trading pairs)"""
        try:
            # Get all open futures positions
            account_info = self.binance_client.client.futures_account()
            
            # Get current prices for all symbols and update last_prices
            ticker_prices = {}
            try:
                # Use futures_symbol_ticker for better compatibility
                tickers = self.binance_client.client.futures_symbol_ticker()
                for ticker in tickers:
                    symbol = ticker['symbol']
                    # The field is 'price' in symbol_ticker response
                    price = float(ticker.get('price', 0))
                    if price > 0:
                        ticker_prices[symbol] = price
                        # Update last_prices for bot trading pairs
                        if symbol in self.config.trading_pairs:
                            self.last_prices[symbol] = price
            except Exception as e:
                # Fallback: Try to get prices for specific symbols only
                try:
                    for symbol in self.config.trading_pairs:
                        ticker = self.binance_client.client.futures_symbol_ticker(symbol=symbol)
                        if ticker and 'price' in ticker:
                            price = float(ticker['price'])
                            ticker_prices[symbol] = price
                            self.last_prices[symbol] = price
                except Exception as e2:
                    self.logger.debug(f"Could not fetch ticker prices: {e2}")
                    ticker_prices = {}
            
            live_positions = {}
            
            for position in account_info['positions']:
                symbol = position['symbol']
                size = float(position.get('positionAmt', 0))
                
                # Skip if no position
                if abs(size) < 0.0001:
                    continue
                
                # IMPORTANT: Only track positions for scalping bot trading pairs
                if symbol not in self.config.trading_pairs:
                    continue
                
                # Get entry price and current price
                entry_price = float(position.get('entryPrice', 0))
                mark_price = float(position.get('markPrice', 0))
                
                # If mark price is 0, try to get from ticker
                if mark_price == 0 and symbol in ticker_prices:
                    mark_price = ticker_prices[symbol]
                    
                # Calculate unrealized PnL manually if not provided
                unrealized_pnl = float(position.get('unRealizedProfit', 0))
                if unrealized_pnl == 0 and entry_price > 0 and mark_price > 0:
                    if size > 0:  # Long position
                        unrealized_pnl = (mark_price - entry_price) * abs(size)
                    else:  # Short position
                        unrealized_pnl = (entry_price - mark_price) * abs(size)
                
                # Calculate percentage
                percentage = 0
                if entry_price > 0:
                    if size > 0:  # Long
                        percentage = ((mark_price - entry_price) / entry_price) * 100
                    else:  # Short
                        percentage = ((entry_price - mark_price) / entry_price) * 100
                
                # Convert to our position format (handle missing fields safely)
                live_positions[symbol] = {
                    'symbol': symbol,
                    'direction': 'BUY' if size > 0 else 'SELL',
                    'quantity': abs(size),
                    'entry_price': entry_price,
                    'unrealized_pnl': unrealized_pnl,
                    'position_side': position.get('positionSide', 'BOTH'),
                    'leverage': int(position.get('leverage', 1)),
                    'size': size,
                    'mark_price': mark_price,
                    'percentage': percentage
                }
            
            # Compare with bot's tracked positions
            bot_positions = set(self.positions.keys())
            live_position_symbols = set(live_positions.keys())
            
            # Handle positions that were closed externally (by SL/TP orders)
            closed_externally = bot_positions - live_position_symbols
            for symbol in closed_externally:
                position = self.positions[symbol]
                
                # If this was a bot-generated trade, record it for ML training
                if position.get('signal_type') != 'EXTERNAL':
                    self.logger.info(f"🔄 Bot position {symbol} was closed by SL/TP order, getting real P&L from Binance...")
                    
                    # Wait a moment for Binance API to record the trade
                    await asyncio.sleep(2)
                    
                    # Get real P&L from Binance API
                    real_pnl = await self.get_real_pnl_from_binance(symbol, position)
                    
                    if real_pnl is not None:
                        self.daily_pnl += real_pnl
                        
                        # Record trade outcome for AI training with REAL P&L
                        if position.get('signal_data') and position.get('market_data'):
                            self.logger.info(f"🤖 Recording AI training data for {symbol} with REAL P&L: ${real_pnl:.4f}")
                            
                            # Ensure entry_time is datetime object
                            entry_time = position.get('entry_time')
                            if isinstance(entry_time, str):
                                entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
                            elif entry_time is None:
                                entry_time = datetime.now()
                            
                            trade_result = {
                                'symbol': symbol,
                                'pnl': real_pnl,  # Use REAL P&L from Binance
                                'duration_minutes': (datetime.now() - entry_time).total_seconds() / 60,
                                'exit_reason': "Stop loss or take profit hit"
                            }
                            self.ai_analyzer.record_trade_outcome(
                                position['signal_data'], 
                                position['market_data'], 
                                trade_result
                            )
                            
                            # Check if we should retrain the model
                            if self.ai_analyzer.should_retrain():
                                self.logger.info("🧠 Starting AI model retraining...")
                                success = self.ai_analyzer.train_model()
                                if success:
                                    self.logger.info("✅ AI model retrained successfully")
                        
                        # Update stats with REAL P&L
                        if real_pnl > 0:
                            self.winning_trades += 1
                            self.state_manager.update_trade_stats(real_pnl, True)
                            self.logger.info(f"✅ REAL PROFIT: {symbol} | Real P&L: ${real_pnl:.4f} | Stop loss or take profit hit")
                        else:
                            self.losing_trades += 1
                            self.state_manager.update_trade_stats(real_pnl, False)
                            self.logger.info(f"❌ REAL LOSS: {symbol} | Real P&L: ${real_pnl:.4f} | Stop loss or take profit hit")
                    else:
                        self.logger.warning(f"⚠️  Could not get real P&L for {symbol}, using estimated")
                        # Fallback to estimated P&L
                        current_price = self.last_prices.get(symbol, position['entry_price'])
                        if position['direction'] == 'BUY':
                            pnl = (current_price - position['entry_price']) * position['quantity']
                        else:
                            pnl = (position['entry_price'] - current_price) * position['quantity']
                        self.daily_pnl += pnl
                    
                    # Remove from tracking
                    del self.positions[symbol]
                    
                else:
                    self.logger.warning(f"🔄 External position {symbol} was closed, removing from tracking")
                    del self.positions[symbol]
                    # Record as neutral outcome for external positions
                    self.state_manager.update_trade_stats(0.0, False)
            
            # Add positions that were opened externally (rare but possible)
            new_external = live_position_symbols - bot_positions
            for symbol in new_external:
                live_pos = live_positions[symbol]
                
                # Check if this is a LIMIT order that just got filled
                if symbol in self.pending_limit_orders:
                    # This was our LIMIT order that got filled!
                    self.trades_executed += 1
                    self.logger.info(f"✅ LIMIT order filled for {symbol}")
                    del self.pending_limit_orders[symbol]
                else:
                    self.logger.warning(f"📍 Found external position {symbol}: {live_pos['direction']} {live_pos['quantity']}")
                
                # Add to tracking with minimal info
                self.positions[symbol] = {
                    'order_id': None,
                    'direction': live_pos['direction'],
                    'entry_price': live_pos['entry_price'],
                    'stop_loss': live_pos['entry_price'] * (0.995 if live_pos['direction'] == 'BUY' else 1.005),
                    'take_profit': live_pos['entry_price'] * (1.005 if live_pos['direction'] == 'BUY' else 0.995),
                    'quantity': live_pos['quantity'],
                    'entry_time': datetime.now(),
                    'signal_type': 'EXTERNAL',
                    'signal_data': {},
                    'market_data': {},
                    'ai_analysis': None
                }
            
            # Update state if changes detected
            if closed_externally or new_external:
                self.state_manager.save_positions(self.positions)
                self.logger.info(f"🔄 Synced live positions: {len(self.positions)} tracked (bot pairs only)")
                
            return live_positions
            
        except Exception as e:
            self.logger.error(f"Failed to sync live positions: {e}")
            return {}
    
    def format_price(self, symbol: str, price: float) -> str:
        """Format price with correct precision for symbol"""
        try:
            if symbol in self.symbol_info:
                # Find PRICE_FILTER to get tick size
                for filter_info in self.symbol_info[symbol].get('filters', []):
                    if filter_info['filterType'] == 'PRICE_FILTER':
                        tick_size = float(filter_info['tickSize'])
                        
                        # Round price to nearest tick
                        rounded_price = round(price / tick_size) * tick_size
                        
                        # Calculate precision from tick size
                        if tick_size >= 1.0:
                            precision = 0
                        else:
                            precision = len(str(tick_size).rstrip('0').split('.')[-1])
                        
                        return f"{rounded_price:.{precision}f}"
            
            # Fallback precision by symbol
            if 'USDT' in symbol:
                if symbol in ['BTCUSDT', 'ETHUSDT']:
                    return f"{price:.2f}"
                elif symbol in ['SOLUSDT', 'BNBUSDT']:
                    return f"{price:.3f}"  # SOL needs 3 decimals
                else:
                    return f"{price:.4f}"
            
            return f"{price:.4f}"
            
        except Exception as e:
            self.logger.error(f"Error formatting price for {symbol}: {e}")
            return f"{price:.4f}"  # Safe fallback
    
    def format_quantity(self, symbol: str, quantity: float) -> str:
        """Format quantity with correct precision for symbol"""
        try:
            if symbol in self.symbol_info:
                # Find LOT_SIZE to get step size
                for filter_info in self.symbol_info[symbol].get('filters', []):
                    if filter_info['filterType'] == 'LOT_SIZE':
                        step_size = float(filter_info['stepSize'])
                        
                        # Round quantity to nearest step
                        rounded_quantity = round(quantity / step_size) * step_size
                        
                        # Calculate precision from step size
                        if step_size >= 1.0:
                            precision = 0
                        else:
                            precision = len(str(step_size).rstrip('0').split('.')[-1])
                        
                        return f"{rounded_quantity:.{precision}f}"
            
            # Fallback precision by symbol
            if 'USDT' in symbol:
                if symbol in ['BTCUSDT', 'ETHUSDT']:
                    return f"{quantity:.3f}"
                elif symbol in ['SOLUSDT']:
                    return f"{quantity:.1f}"  # SOL uses 1 decimal for quantity
                else:
                    return f"{quantity:.1f}"
            
            return f"{quantity:.0f}"
            
        except Exception as e:
            self.logger.error(f"Error formatting quantity for {symbol}: {e}")
            return f"{quantity:.3f}"  # Safe fallback
    
    async def get_recent_candles(self, symbol: str, limit: int = 100) -> List[Dict]:
        """Get recent candles based on configured timeframe"""
        try:
            klines = self.binance_client.get_historical_klines(
                symbol=symbol,
                interval=self.config.scalping_settings.timeframe,
                limit=limit
            )
            
            if not klines:
                return []
            
            # Convert to standardized format
            candles = []
            for kline in klines:
                candles.append({
                    'timestamp': kline[0],
                    'open': kline[1],
                    'high': kline[2],
                    'low': kline[3],
                    'close': kline[4],
                    'volume': kline[5]
                })
            
            return candles
            
        except Exception as e:
            self.logger.error(f"Failed to get candles for {symbol}: {e}")
            return []
    
    async def get_real_pnl_from_binance(self, symbol: str, position: Dict) -> Optional[float]:
        """Get real realized P&L from Binance API for bot trading pairs only"""
        try:
            # Only get P&L for bot trading pairs
            if symbol not in self.config.trading_pairs:
                self.logger.warning(f"⚠️  {symbol} not in bot trading pairs, skipping real P&L fetch")
                return None
                
            # Get position entry time
            entry_time = position.get('entry_time')
            if isinstance(entry_time, str):
                entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
            elif entry_time is None:
                entry_time = datetime.now() - timedelta(hours=1)  # Default lookback
            
            # Convert to timestamp for API with wider time range
            start_time = int((entry_time - timedelta(minutes=10)).timestamp() * 1000)
            end_time = int((datetime.now() + timedelta(minutes=5)).timestamp() * 1000)
            
            # Get user trades for this symbol in the time range
            trades = self.binance_client.client.futures_account_trades(
                symbol=symbol,
                startTime=start_time,
                endTime=end_time,
                limit=100
            )
            
            # Also try getting recent trades without time filter as fallback
            if not trades:
                self.logger.info(f"📊 No trades in time range, trying recent trades for {symbol}...")
                trades = self.binance_client.client.futures_account_trades(
                    symbol=symbol,
                    limit=20
                )
            
            if not trades:
                self.logger.warning(f"⚠️  No trades found for {symbol} in time range")
                return None
            
            # Calculate total realized P&L for this position
            total_pnl = 0.0
            total_commission = 0.0
            trade_count = 0
            recent_trades = []
            
            # Filter trades that are likely from this position (last 60 minutes, more flexible)
            recent_time = datetime.now() - timedelta(minutes=60)
            recent_timestamp = int(recent_time.timestamp() * 1000)
            
            # Process only very recent trades to find position-closing trades
            for trade in trades:
                trade_time = int(trade.get('time', 0))
                realized_pnl = float(trade.get('realizedPnl', 0))
                commission = float(trade.get('commission', 0))
                qty = float(trade.get('qty', 0))
                
                # STRICT: Only consider trades from last 10 minutes to avoid counting old canceled orders
                very_recent_time = datetime.now() - timedelta(minutes=10)
                very_recent_timestamp = int(very_recent_time.timestamp() * 1000)
                is_very_recent = trade_time >= very_recent_timestamp
                
                # STRICT: Must have meaningful realized P&L (not just tiny fees from cancellations)
                has_meaningful_pnl = abs(realized_pnl) > 0.001
                
                # STRICT: Must have reasonable quantity (actual position size, not micro-trades)
                has_reasonable_qty = qty > 0.0001
                
                if is_very_recent and has_meaningful_pnl and has_reasonable_qty:
                    total_pnl += realized_pnl
                    total_commission += commission
                    trade_count += 1
                    recent_trades.append({
                        'time': trade_time,
                        'side': trade.get('side'),
                        'qty': qty,
                        'price': trade.get('price'),
                        'realizedPnl': realized_pnl,
                        'commission': commission
                    })
            
            if trade_count > 0:
                # Net P&L after all fees (only from actual position-closing trades)
                net_pnl = total_pnl - total_commission
                
                # STRICT VALIDATION: Must be reasonable trade count for a single position (1-3 trades max)
                if trade_count <= 3 and abs(total_pnl) > 0.01:  # Max 3 trades and meaningful P&L > $0.01
                    self.logger.info(f"📊 Real P&L for {symbol}: Gross=${total_pnl:.4f}, Fees=${total_commission:.4f}, Net=${net_pnl:.4f} ({trade_count} trades)")
                    self.logger.debug(f"   Position-closing trades: {recent_trades}")
                    return net_pnl
                else:
                    self.logger.warning(f"⚠️  Rejected P&L for {symbol}: {trade_count} trades with total P&L ${total_pnl:.4f} (likely canceled orders or invalid data)")
                    return None
            
            # Try to get P&L from position history if no trades with realized PnL
            self.logger.info(f"📊 No recent trades with realized P&L for {symbol}, checking position income...")
            return await self.get_pnl_from_income_history(symbol, entry_time)
                
        except Exception as e:
            self.logger.error(f"Error fetching real P&L for {symbol}: {e}")
            return None
    
    async def get_pnl_from_income_history(self, symbol: str, entry_time: datetime) -> Optional[float]:
        """Fallback method to get P&L from income history"""
        try:
            # Get income history for realized P&L with wider time range
            start_time = int((entry_time - timedelta(minutes=15)).timestamp() * 1000)
            end_time = int((datetime.now() + timedelta(minutes=5)).timestamp() * 1000)
            
            # Try to get all types of income to find realized P&L
            income_types = ['REALIZED_PNL', 'COMMISSION']
            all_income = []
            
            for income_type in income_types:
                try:
                    income_history = self.binance_client.client.futures_income_history(
                        symbol=symbol,
                        incomeType=income_type,
                        startTime=start_time,
                        endTime=end_time,
                        limit=100
                    )
                    if income_history:
                        all_income.extend(income_history)
                except Exception as e:
                    self.logger.debug(f"Could not fetch {income_type} for {symbol}: {e}")
            
            if all_income:
                # Calculate net P&L (realized PnL minus commissions)
                realized_pnl = 0.0
                commissions = 0.0
                
                for record in all_income:
                    income_type = record.get('incomeType', '')
                    income_value = float(record.get('income', 0))
                    
                    if income_type == 'REALIZED_PNL':
                        realized_pnl += income_value
                    elif income_type == 'COMMISSION':
                        commissions += abs(income_value)  # Commissions are usually negative
                
                net_pnl = realized_pnl - commissions
                self.logger.info(f"📊 P&L from income history for {symbol}: Realized=${realized_pnl:.4f}, Commission=${commissions:.4f}, Net=${net_pnl:.4f} ({len(all_income)} records)")
                return net_pnl
            else:
                # Final fallback - try getting recent income without symbol filter
                try:
                    recent_income = self.binance_client.client.futures_income_history(
                        incomeType='REALIZED_PNL',
                        startTime=start_time,
                        limit=20
                    )
                    if recent_income:
                        # Find income for our symbol
                        symbol_income = [r for r in recent_income if r.get('symbol') == symbol]
                        if symbol_income:
                            total_pnl = sum(float(r.get('income', 0)) for r in symbol_income)
                            self.logger.info(f"📊 Found recent P&L for {symbol}: ${total_pnl:.4f}")
                            return total_pnl
                except Exception:
                    pass
                
                self.logger.warning(f"⚠️  No income history found for {symbol}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error fetching income history for {symbol}: {e}")
            return None
    
    async def cancel_existing_orders(self, symbol: str):
        """Cancel existing open orders for the symbol, but preserve TP/SL for active positions"""
        try:
            # Get all open orders for this symbol
            open_orders = self.binance_client.client.futures_get_open_orders(symbol=symbol)
            
            if not open_orders:
                return
                
            # Check if we have an active position for this symbol
            has_active_position = symbol in self.positions
            
            orders_to_cancel = []
            orders_to_preserve = []
            
            for order in open_orders:
                order_type = order.get('type', '')
                
                # If we have an active position, preserve TP/SL orders
                if has_active_position and order_type in ['STOP_MARKET', 'TAKE_PROFIT_MARKET', 'TAKE_PROFIT', 'STOP']:
                    orders_to_preserve.append(order)
                else:
                    orders_to_cancel.append(order)
            
            if orders_to_cancel:
                self.logger.info(f"🗑️  Found {len(orders_to_cancel)} orders to cancel for {symbol} (preserving {len(orders_to_preserve)} TP/SL orders)...")
                
                # Cancel only the orders that should be canceled
                for order in orders_to_cancel:
                    try:
                        result = self.binance_client.client.futures_cancel_order(
                            symbol=symbol,
                            orderId=order['orderId']
                        )
                        self.logger.info(f"   ❌ Canceled order #{order['orderId']} ({order['type']})")
                        
                        # If this was a pending LIMIT order, remove it from tracking
                        if symbol in self.pending_limit_orders and self.pending_limit_orders[symbol] == order['orderId']:
                            del self.pending_limit_orders[symbol]
                            self.logger.info(f"   🚫 Removed canceled LIMIT order from pending")
                    except Exception as e:
                        self.logger.warning(f"   ⚠️  Failed to cancel order #{order['orderId']}: {e}")
            
            if orders_to_preserve:
                self.logger.info(f"   ✅ Preserved {len(orders_to_preserve)} TP/SL orders for active position {symbol}")
                        
        except Exception as e:
            self.logger.error(f"Error canceling existing orders for {symbol}: {e}")

    async def execute_trade(self, signal: ScalpSignal) -> bool:
        """Execute scalping trade"""
        try:
            symbol = signal.symbol
            side = 'BUY' if signal.direction == 'BUY' else 'SELL'
            
            # Cancel any existing open orders for this symbol first
            await self.cancel_existing_orders(symbol)
            
            # Calculate position size with AI adjustment
            margin = self.config.risk_management.margin_per_trade_usd
            leverage = self.config.risk_management.leverage
            
            # Apply AI position multiplier
            ai_multiplier = getattr(signal, 'ai_multiplier', 1.0)
            adjusted_margin = margin * ai_multiplier
            
            position_value = adjusted_margin * leverage
            quantity = position_value / signal.entry_price
            
            self.logger.info(f"   💰 Margin: ${margin:.1f} × AI({ai_multiplier:.2f}) = ${adjusted_margin:.1f}")
            
            # Format quantity with proper precision using exchange info
            formatted_quantity = self.format_quantity(symbol, quantity)
            
            self.logger.info(f"🚀 SCALP TRADE: {side} {symbol}")
            self.logger.info(f"   Entry: ${signal.entry_price:.4f} | Size: {formatted_quantity}")
            self.logger.info(f"   SL: ${signal.stop_loss:.4f} | TP: ${signal.take_profit:.4f}")
            
            # Debug symbol info
            if symbol in self.symbol_info:
                for filter_info in self.symbol_info[symbol].get('filters', []):
                    if filter_info['filterType'] == 'PRICE_FILTER':
                        tick_size = filter_info['tickSize']
                        self.logger.debug(f"   {symbol} tick size: {tick_size}")
                    elif filter_info['filterType'] == 'LOT_SIZE':
                        step_size = filter_info['stepSize']
                        self.logger.debug(f"   {symbol} step size: {step_size}")
            
            # Place limit order for better fills
            if self.config.execution.order_type == 'LIMIT':
                # Use current market price for better fills (not signal price)
                current_price = self.last_prices.get(symbol, signal.entry_price)
                
                # Adjust entry price with favorable slippage (better fills)
                if signal.direction == 'BUY':
                    limit_price = current_price * 0.9995  # -0.05% for LONG (try to pay less)
                else:
                    limit_price = current_price * 1.0005  # +0.05% for SHORT (try to receive more)
                
                # Format price with proper precision using exchange info
                formatted_price = self.format_price(symbol, limit_price)
                
                # Log the order details
                self.logger.info(f"   📊 Placing LIMIT order: Current ${current_price:.4f} → Limit ${limit_price:.4f}")
                
                # Try with position side for hedge mode
                try:
                    position_side = 'LONG' if signal.direction == 'BUY' else 'SHORT'
                    order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=side,
                        type='LIMIT',
                        quantity=formatted_quantity,
                        price=formatted_price,
                        timeInForce='GTC',  # Good Till Cancel for better execution
                        positionSide=position_side
                    )
                except Exception as e:
                    # Fallback without position side
                    order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=side,
                        type='LIMIT',
                        quantity=formatted_quantity,
                        price=formatted_price,
                        timeInForce='GTC'  # Good Till Cancel
                    )
            else:
                # Market order
                try:
                    position_side = 'LONG' if signal.direction == 'BUY' else 'SHORT'
                    order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=side,
                        type='MARKET',
                        quantity=formatted_quantity,
                        positionSide=position_side
                    )
                except Exception:
                    order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=side,
                        type='MARKET',
                        quantity=formatted_quantity
                    )
            
            if order and order.get('orderId'):
                # Store position with AI data for training
                self.positions[symbol] = {
                    'order_id': order['orderId'],
                    'direction': signal.direction,
                    'entry_price': signal.entry_price,
                    'stop_loss': signal.stop_loss,
                    'take_profit': signal.take_profit,
                    'quantity': float(formatted_quantity),
                    'entry_time': signal.timestamp or datetime.now(),
                    'signal_type': signal.signal_type,
                    'signal_data': getattr(signal, 'signal_data', {}),
                    'market_data': getattr(signal, 'market_data', {}),
                    'ai_analysis': getattr(signal, 'ai_analysis', None)
                }
                
                # Save position to state immediately
                self.state_manager.save_positions(self.positions)
                self.state_manager.save_last_signal(symbol, signal)
                
                # Only increment trades for MARKET orders (always filled)
                # LIMIT orders will be counted when they're actually filled
                if self.config.execution.order_type == 'MARKET':
                    self.trades_executed += 1
                else:
                    # Track LIMIT order to count when filled
                    self.pending_limit_orders[symbol] = order['orderId']
                    self.logger.info(f"⏳ LIMIT order placed, waiting for fill...")
                    
                self.logger.info(f"✅ Scalp order placed: {order['orderId']}")
                
                # Place stop loss and take profit orders
                await self.place_sl_tp_orders(symbol, signal)
                
                return True
            
        except Exception as e:
            self.logger.error(f"Failed to execute trade for {signal.symbol}: {e}")
            return False
        
        return False
    
    async def place_sl_tp_orders(self, symbol: str, signal: ScalpSignal):
        """Place both stop loss and take profit orders"""
        try:
            position = self.positions[symbol]
            quantity = self.format_quantity(symbol, position['quantity'])
            position_side = 'LONG' if signal.direction == 'BUY' else 'SHORT'
            
            # Place Stop Loss Order
            stop_side = 'SELL' if signal.direction == 'BUY' else 'BUY'
            stop_price = self.format_price(symbol, signal.stop_loss)
            
            try:
                stop_order = self.binance_client.client.futures_create_order(
                    symbol=symbol,
                    side=stop_side,
                    type='STOP_MARKET',
                    quantity=quantity,
                    stopPrice=stop_price,
                    positionSide=position_side,
                    workingType='MARK_PRICE'
                )
                if stop_order:
                    self.logger.info(f"🛑 Stop loss placed for {symbol} at ${stop_price}: Order #{stop_order['orderId']}")
            except Exception as e:
                try:
                    # Fallback without position side
                    stop_order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=stop_side,
                        type='STOP_MARKET',
                        quantity=quantity,
                        stopPrice=stop_price,
                        reduceOnly=True
                    )
                    if stop_order:
                        self.logger.info(f"🛑 Stop loss placed for {symbol} at ${stop_price}")
                except Exception as e2:
                    self.logger.error(f"Failed to place stop loss for {symbol}: {e2}")
            
            # Place Take Profit Order
            tp_side = 'SELL' if signal.direction == 'BUY' else 'BUY'
            tp_price = self.format_price(symbol, signal.take_profit)
            
            try:
                tp_order = self.binance_client.client.futures_create_order(
                    symbol=symbol,
                    side=tp_side,
                    type='TAKE_PROFIT_MARKET',
                    quantity=quantity,
                    stopPrice=tp_price,
                    positionSide=position_side,
                    workingType='MARK_PRICE'
                )
                if tp_order:
                    self.logger.info(f"🎯 Take profit placed for {symbol} at ${tp_price}: Order #{tp_order['orderId']}")
            except Exception as e:
                try:
                    # Fallback without position side
                    tp_order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=tp_side,
                        type='TAKE_PROFIT_MARKET',
                        quantity=quantity,
                        stopPrice=tp_price,
                        reduceOnly=True
                    )
                    if tp_order:
                        self.logger.info(f"🎯 Take profit placed for {symbol} at ${tp_price}")
                except Exception as e2:
                    self.logger.error(f"Failed to place take profit for {symbol}: {e2}")
                
        except Exception as e:
            self.logger.error(f"Failed to place SL/TP orders for {symbol}: {e}")
    
    async def monitor_positions(self):
        """Monitor open positions for exits"""
        if not self.positions:
            return
        
        for symbol in list(self.positions.keys()):
            try:
                position = self.positions[symbol]
                current_price = self.last_prices.get(symbol)
                
                if not current_price:
                    continue
                
                # Ensure entry_time is a datetime object
                entry_time = position.get('entry_time')
                if isinstance(entry_time, str):
                    entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
                elif entry_time is None:
                    entry_time = datetime.now()
                    position['entry_time'] = entry_time
                
                # Check if should exit
                should_exit, reason = self.strategy.should_exit_position(
                    position, current_price, entry_time
                )
                
                if should_exit:
                    await self.close_position(symbol, reason)
                else:
                    # Update trailing stop if enabled
                    new_stop = self.strategy.update_trailing_stop(position, current_price)
                    if new_stop != position['stop_loss']:
                        position['stop_loss'] = new_stop
                        self.logger.info(f"📈 Updated trailing stop for {symbol}: ${new_stop:.4f}")
                
            except Exception as e:
                self.logger.error(f"Error monitoring position {symbol}: {e}")
    
    async def close_position(self, symbol: str, reason: str):
        """Close position manually with live position verification"""
        try:
            if symbol not in self.positions:
                return
            
            # First check if position still exists live
            live_positions = await self.sync_live_positions()
            if symbol not in live_positions:
                self.logger.warning(f"⚠️  Position {symbol} already closed externally")
                # Remove from tracking
                if symbol in self.positions:
                    del self.positions[symbol]
                    self.state_manager.save_positions(self.positions)
                return
            
            # Get live position data for accurate closing
            live_pos = live_positions[symbol]
            position = self.positions[symbol]
            
            # Use live position data for closing
            side = 'SELL' if live_pos['size'] > 0 else 'BUY'  # Opposite of current position
            actual_quantity = abs(live_pos['size'])
            
            # Format quantity with proper precision
            formatted_quantity = self.format_quantity(symbol, actual_quantity)
            
            self.logger.info(f"🔄 Closing {symbol}: {side} {formatted_quantity} ({reason})")
            
            # Close position with multiple fallback methods
            close_order = None
            
            # Method 1: Try with position side (hedge mode)
            try:
                position_side = live_pos['position_side']  # Use actual position side from live data
                close_order = self.binance_client.client.futures_create_order(
                    symbol=symbol,
                    side=side,
                    type='MARKET',
                    quantity=formatted_quantity,
                    positionSide=position_side
                )
                self.logger.debug(f"✅ Closed with position side: {position_side}")
                
            except Exception as e1:
                self.logger.warning(f"Failed hedge mode close: {e1}")
                
                # Method 2: Try with reduceOnly flag
                try:
                    close_order = self.binance_client.client.futures_create_order(
                        symbol=symbol,
                        side=side,
                        type='MARKET',
                        quantity=formatted_quantity,
                        reduceOnly=True
                    )
                    self.logger.debug("✅ Closed with reduceOnly")
                    
                except Exception as e2:
                    self.logger.warning(f"Failed reduceOnly close: {e2}")
                    
                    # Method 3: Basic market order (last resort)
                    try:
                        close_order = self.binance_client.client.futures_create_order(
                            symbol=symbol,
                            side=side,
                            type='MARKET',
                            quantity=formatted_quantity
                        )
                        self.logger.debug("✅ Closed with basic order")
                        
                    except Exception as e3:
                        self.logger.error(f"All close methods failed for {symbol}: {e3}")
                        return
            
            if close_order:
                # Get current price for logging (needed regardless of P&L calculation method)
                current_price = self.last_prices.get(symbol, position['entry_price'])
                
                # Get REAL P&L from Binance API for bot trading pairs
                real_pnl = await self.get_real_pnl_from_binance(symbol, position)
                
                if real_pnl is not None:
                    self.daily_pnl += real_pnl
                    pnl = real_pnl
                    self.logger.info(f"💰 Using REAL P&L from Binance: ${real_pnl:.4f}")
                else:
                    # Fallback to estimated P&L using current_price
                    if position['direction'] == 'BUY':
                        pnl = (current_price - position['entry_price']) * position['quantity']
                    else:
                        pnl = (position['entry_price'] - current_price) * position['quantity']
                    self.daily_pnl += pnl
                    self.logger.warning(f"⚠️  Using estimated P&L: ${pnl:.4f}")
                
                # Record trade outcome for AI training
                self.logger.debug(f"Position keys: {list(position.keys())}")
                
                # Check if this is a bot-generated trade (not external/manual)
                is_bot_trade = (position.get('signal_type') != 'EXTERNAL' and 
                              'signal_data' in position and 'market_data' in position)
                
                if is_bot_trade and position['signal_data'] and position['market_data']:
                    self.logger.info(f"🤖 Recording AI training data for {symbol} with REAL P&L: ${pnl:.4f}")
                    
                    # Ensure entry_time is datetime object
                    entry_time = position.get('entry_time')
                    if isinstance(entry_time, str):
                        entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
                    elif entry_time is None:
                        entry_time = datetime.now()
                    
                    trade_result = {
                        'symbol': symbol,
                        'pnl': pnl,  # Use REAL P&L from Binance
                        'duration_minutes': (datetime.now() - entry_time).total_seconds() / 60,
                        'exit_reason': reason
                    }
                    self.ai_analyzer.record_trade_outcome(
                        position['signal_data'], 
                        position['market_data'], 
                        trade_result
                    )
                    
                    # Check if we should retrain the model
                    if self.ai_analyzer.should_retrain():
                        self.logger.info("🧠 Starting AI model retraining...")
                        success = self.ai_analyzer.train_model()
                        if success:
                            self.logger.info("✅ AI model retrained successfully")
                elif position.get('signal_type') == 'EXTERNAL':
                    self.logger.info(f"⚠️  Not recording ML data for external position {symbol}")
                else:
                    self.logger.warning(f"⚠️  Missing ML data for bot trade {symbol} - signal_data: {bool(position.get('signal_data'))}, market_data: {bool(position.get('market_data'))}")
                
                if pnl > 0:
                    self.winning_trades += 1
                    self.state_manager.update_trade_stats(pnl, True)
                    self.logger.info(f"✅ PROFIT: {symbol} closed at ${current_price:.4f} | P&L: ${pnl:.2f} | {reason}")
                else:
                    self.losing_trades += 1
                    self.state_manager.update_trade_stats(pnl, False)
                    self.logger.info(f"❌ LOSS: {symbol} closed at ${current_price:.4f} | P&L: ${pnl:.2f} | {reason}")
                
                # Remove position
                del self.positions[symbol]
                
                # Save updated positions to state immediately
                self.state_manager.save_positions(self.positions)
                
                # Update dashboard immediately after position close
                await self.display_status()
                
        except Exception as e:
            self.logger.error(f"Failed to close position {symbol}: {e}")
    
    async def scan_for_signals(self):
        """Scan all pairs for scalping signals"""
        # Periodic debug logging (every 5 minutes)
        show_debug = not hasattr(self, '_last_debug_time') or \
                    (datetime.now() - self._last_debug_time).total_seconds() > 300
        
        for symbol in self.config.trading_pairs:
            try:
                # Skip if already have position
                if symbol in self.positions:
                    continue
                
                # Check cooldown after loss
                if symbol in self.last_signal_time:
                    cooldown = self.config.scalping_settings.cooldown_after_loss_seconds
                    if datetime.now() - self.last_signal_time[symbol] < timedelta(seconds=cooldown):
                        continue
                
                # Get recent candles (need 120+ for EMA99 calculation)
                candles = await self.get_recent_candles(symbol, limit=120)
                if show_debug:
                    self.logger.info(f"📈 {symbol} Collected {len(candles)} candles for analysis")
                if len(candles) < 101:  # Need at least 101 for EMA99 + buffer
                    if show_debug:
                        self.logger.info(f"⚠️  {symbol} Insufficient candles: {len(candles)} < 101 (need for EMA99)")
                    continue
                
                # Update current price
                self.last_prices[symbol] = float(candles[-1]['close'])
                
                # Generate signal
                signal = self.strategy.generate_signal(symbol, candles)
                
                # Log signals when found (regardless of debug schedule)
                if signal:
                    self.logger.info(f"📊 {symbol} Signal: {signal.signal_type} | Confidence: {signal.confidence:.3f} | Entry: ${signal.entry_price:.4f}")
                elif show_debug:
                    # Only log "no signal" during debug periods to avoid spam
                    self.logger.info(f"📊 {symbol} No signal generated")
                
                if signal and signal.confidence > 0.5:  # Reasonable threshold for live trading
                    # AI Analysis
                    market_data = {
                        'price_history': [float(c['close']) for c in candles[-20:]],
                        'highs': [float(c['high']) for c in candles[-10:]],
                        'lows': [float(c['low']) for c in candles[-10:]],
                        'volume_history': [float(c['volume']) for c in candles[-10:]],
                        'rsi_history': [self.strategy.calculate_rsi(np.array([float(c['close']) for c in candles[:i+15]])) for i in range(max(0, len(candles)-10), len(candles))],
                        'atr': signal.atr if hasattr(signal, 'atr') else None,
                        'recent_signal_count': len([t for t in self.last_signal_time.values() if datetime.now() - t < timedelta(hours=1)])
                    }
                    
                    signal_data = {
                        'rsi': signal.rsi,
                        'current_price': signal.entry_price,
                        'volume_ratio': signal.volume_ratio,
                        'confidence': signal.confidence,
                        'trendline_strength': getattr(signal, 'trendline_strength', 0.5),
                        'sr_strength': getattr(signal, 'sr_strength', 0.5),
                        'break_magnitude': 0.002,  # Default break magnitude
                        'support_level': getattr(signal, 'ema21', signal.entry_price * 0.99),  # Use EMA21 as support/resistance reference
                        'resistance_level': getattr(signal, 'ema12', signal.entry_price * 1.01),  # Use EMA12 as resistance reference
                        'signal_type': signal.signal_type
                    }
                    
                    # Get AI analysis
                    ai_analysis = self.ai_analyzer.analyze_signal(signal_data, market_data)
                    
                    self.logger.info(f"🎯 SCALP SIGNAL: {signal.symbol} {signal.direction} | {signal.signal_type}")
                    self.logger.info(f"   Strategy Confidence: {signal.confidence:.2f} | AI: {ai_analysis.recommendation}")
                    self.logger.info(f"   AI Confidence: {ai_analysis.confidence:.2f} | Market: {ai_analysis.market_regime}")
                    self.logger.info(f"   Position Multiplier: {ai_analysis.position_multiplier:.2f} | {signal.reason}")
                    
                    # Check AI recommendation
                    if ai_analysis.recommendation == 'SKIP':
                        self.logger.info(f"   🤖 AI SKIP: Low confidence or unfavorable conditions")
                        continue
                    
                    # Adjust signal based on AI
                    original_confidence = signal.confidence
                    signal.confidence = (signal.confidence + ai_analysis.confidence) / 2  # Blend confidences
                    signal.ai_multiplier = ai_analysis.position_multiplier
                    signal.ai_analysis = ai_analysis
                    signal.signal_data = signal_data  # Store for AI training
                    signal.market_data = market_data  # Store for AI training
                    
                    if signal.confidence > 0.55:  # Lower threshold with AI
                        # Execute trade
                        success = await self.execute_trade(signal)
                        if success:
                            self.last_signal_time[symbol] = datetime.now()
                
            except Exception as e:
                self.logger.error(f"Error scanning {symbol}: {e}")
        
        # Update debug timer
        if show_debug:
            self._last_debug_time = datetime.now()
    
    async def display_status(self):
        """Display real-time status with persistent stats"""
        uptime = datetime.now() - self.start_time
        
        # Get all stats including historical
        stats = self.state_manager.get_statistics()
        
        print("\\n" + "="*80)
        print("🔥 SCALPING BOT STATUS (LIVE TRADING)")
        print("="*80)
        print(f"⏰ Uptime: {str(uptime).split('.')[0]} | 📊 Total Trades: {stats['total_trades']}")
        print(f"📈 Wins: {stats['winning_trades']} | 📉 Losses: {stats['losing_trades']} | 🎯 Win Rate: {stats['win_rate']:.1f}%")
        print(f"💰 Total P&L: ${stats['total_pnl']:+.2f} | 🚀 Open Positions: {len(self.positions)}")
        
        # Show today's stats
        today = datetime.now().strftime('%Y-%m-%d')
        if today in stats.get('daily_stats', {}):
            today_stats = stats['daily_stats'][today]
            print(f"📅 Today: {today_stats['trades']} trades | P&L: ${today_stats['pnl']:+.2f}")
        
        # AI Status
        ai_stats = self.ai_analyzer.get_model_stats()
        ai_status = "✅ ACTIVE" if ai_stats['model_loaded'] else "🔄 LEARNING"
        print(f"🤖 AI Model: {ai_status} | Training Samples: {stats['ml_samples']}")
        
        # Show live positions from Binance API (only bot trading pairs)
        try:
            live_positions = await self.sync_live_positions()
            if live_positions:
                print(f"\\n📍 LIVE POSITIONS (Bot Trading Pairs: {', '.join(self.config.trading_pairs)}):")
                for symbol, live_pos in live_positions.items():
                    # Get bot tracking info if available
                    bot_pos = self.positions.get(symbol, {})
                    
                    # Calculate duration if we have entry time
                    duration_str = ""
                    if bot_pos.get('entry_time'):
                        entry_time = bot_pos['entry_time']
                        if isinstance(entry_time, str):
                            entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
                        duration = (datetime.now() - entry_time).total_seconds() / 60
                        duration_str = f" | {duration:.0f}min"
                    
                    # AI multiplier if available
                    ai_mult = bot_pos.get('ai_analysis', {}).get('position_multiplier', 1.0) if isinstance(bot_pos.get('ai_analysis'), dict) else getattr(bot_pos.get('ai_analysis'), 'position_multiplier', 1.0) if bot_pos.get('ai_analysis') else 1.0
                    ai_str = f" | AI: {ai_mult:.2f}x" if bot_pos else ""
                    
                    # Position status
                    status = "🤖 BOT" if symbol in self.positions else "👤 MANUAL"
                    
                    # Use last price if mark price is 0
                    display_price = live_pos['mark_price']
                    if display_price == 0:
                        display_price = self.last_prices.get(symbol, live_pos['entry_price'])
                        
                    # Recalculate PnL if needed
                    pnl = live_pos['unrealized_pnl']
                    percentage = live_pos['percentage']
                    if pnl == 0 and live_pos['entry_price'] > 0 and display_price > 0:
                        if live_pos['direction'] == 'BUY':
                            pnl = (display_price - live_pos['entry_price']) * live_pos['quantity']
                            percentage = ((display_price - live_pos['entry_price']) / live_pos['entry_price']) * 100
                        else:
                            pnl = (live_pos['entry_price'] - display_price) * live_pos['quantity']
                            percentage = ((live_pos['entry_price'] - display_price) / live_pos['entry_price']) * 100
                    
                    print(f"  {status} {symbol}: {live_pos['direction']} | Size: {live_pos['quantity']:.4f} | Entry: ${live_pos['entry_price']:.4f} | Current: ${display_price:.4f}")
                    print(f"    💰 PnL: ${pnl:+.2f} ({percentage:+.2f}%) | Leverage: {live_pos['leverage']}x{ai_str}{duration_str}")
            
            elif self.positions:
                print("\\n📍 BOT TRACKED POSITIONS (live sync pending):")
                for symbol, pos in self.positions.items():
                    current = self.last_prices.get(symbol, pos['entry_price'])
                    pnl = ((current - pos['entry_price']) * pos['quantity']) if pos['direction'] == 'BUY' else ((pos['entry_price'] - current) * pos['quantity'])
                    
                    # Ensure entry_time is datetime object
                    entry_time = pos.get('entry_time')
                    if isinstance(entry_time, str):
                        entry_time = datetime.fromisoformat(entry_time.replace('Z', '+00:00'))
                    elif entry_time is None:
                        entry_time = datetime.now()
                    
                    duration = (datetime.now() - entry_time).total_seconds() / 60
                    ai_mult = pos.get('ai_analysis', {}).get('position_multiplier', 1.0) if isinstance(pos.get('ai_analysis'), dict) else getattr(pos.get('ai_analysis'), 'position_multiplier', 1.0)
                    print(f"  {symbol}: {pos['direction']} | Entry: ${pos['entry_price']:.4f} | Current: ${current:.4f} | P&L: ${pnl:+.2f} | AI: {ai_mult:.2f}x | {duration:.0f}min")
        except Exception as e:
            self.logger.warning(f"Could not fetch live positions for display: {e}")
            # Fallback to bot positions
            if self.positions:
                print("\\n📍 BOT TRACKED POSITIONS:")
                for symbol, pos in self.positions.items():
                    current = self.last_prices.get(symbol, pos['entry_price'])
                    pnl = ((current - pos['entry_price']) * pos['quantity']) if pos['direction'] == 'BUY' else ((pos['entry_price'] - current) * pos['quantity'])
                    print(f"  {symbol}: {pos['direction']} | Entry: ${pos['entry_price']:.4f} | Current: ${current:.4f} | P&L: ${pnl:+.2f}")
        
        print("="*80)
    
    async def main_loop(self):
        """Main trading loop"""
        self.logger.info("🔥 Starting scalping bot main loop")
        last_status_time = datetime.now()
        last_sync_time = datetime.now()
        last_cleanup_time = datetime.now()
        
        while self.is_running:
            try:
                # Sync with live positions every 10 seconds
                if datetime.now() - last_sync_time > timedelta(seconds=10):
                    await self.sync_live_positions()
                    last_sync_time = datetime.now()
                
                # Cleanup old pending orders every 5 minutes
                if datetime.now() - last_cleanup_time > timedelta(minutes=5):
                    self.logger.info("🧹 Periodic cleanup of pending orders (no active/pending positions)...")
                    # Only clean symbols with NO tracked position to avoid canceling fresh entries
                    for symbol in self.config.trading_pairs:
                        if symbol not in self.positions:
                            await self.cancel_existing_orders(symbol)
                    last_cleanup_time = datetime.now()
                
                # Scan for new signals
                await self.scan_for_signals()
                
                # Monitor existing positions
                await self.monitor_positions()
                
                # Display status every 30 seconds
                if datetime.now() - last_status_time > timedelta(seconds=30):
                    await self.display_status()
                    last_status_time = datetime.now()
                
                # High-frequency update (1 second)
                await asyncio.sleep(self.config.monitoring.update_interval_seconds)
                
            except Exception as e:
                self.logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(5)
    
    async def start(self):
        """Start the scalping bot"""
        self.logger.info("🚀 Starting High-Frequency Scalping Bot")
        self.is_running = True
        
        try:
            await self.initialize()
            
            # Cancel any existing pending orders from previous runs
            self.logger.info("🧹 Cleaning up existing pending orders...")
            for symbol in self.config.trading_pairs:
                await self.cancel_existing_orders(symbol)
            
            # Initial sync with live positions
            self.logger.info("🔄 Syncing with live positions...")
            await self.sync_live_positions()
            
            await self.main_loop()
        except Exception as e:
            self.logger.error(f"Error starting bot: {e}")
            self.logger.error(traceback.format_exc())
        finally:
            await self.stop()
    
    async def stop(self):
        """Stop the scalping bot (only closes bot trading pairs)"""
        self.logger.info("🛑 Stopping scalping bot...")
        self.is_running = False
        
        # Cancel any pending orders for bot trading pairs first
        self.logger.info("🗑️  Canceling pending orders for bot trading pairs...")
        for symbol in self.config.trading_pairs:
            await self.cancel_existing_orders(symbol)
        
        # Sync with live positions first to get accurate data
        live_positions = await self.sync_live_positions()
        
        # Close only positions for bot trading pairs
        positions_to_close = []
        for symbol in self.config.trading_pairs:
            if symbol in live_positions or symbol in self.positions:
                positions_to_close.append(symbol)
        
        if positions_to_close:
            self.logger.info(f"🔄 Closing {len(positions_to_close)} bot trading pair positions: {positions_to_close}")
            for symbol in positions_to_close:
                await self.close_position(symbol, "Bot shutdown")
        else:
            self.logger.info("✅ No bot trading pair positions to close")
        
        # Final status
        await self.display_status()
        self.logger.info("✅ Scalping bot stopped (other positions remain open)")


async def main():
    """Main entry point"""
    config_path = 'scalp_bot-v2/scalp_config.json'
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    
    bot = ScalpingBot(config_path)
    
    # Handle shutdown gracefully
    def signal_handler():
        print("\\n🛑 Shutdown signal received...")
        asyncio.create_task(bot.stop())
    
    if sys.platform != 'win32':
        loop = asyncio.get_event_loop()
        for sig in ['SIGINT', 'SIGTERM']:
            loop.add_signal_handler(getattr(signal, sig), signal_handler)
    
    try:
        await bot.start()
    except KeyboardInterrupt:
        print("\\n👋 Scalping bot shutdown complete!")


if __name__ == "__main__":
    asyncio.run(main())
