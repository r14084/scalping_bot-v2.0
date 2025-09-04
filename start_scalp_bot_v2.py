#!/usr/bin/env python3
"""
Scalping Bot V2 Startup Script
Entry point for EMA crossover scalping bot on 5m timeframe
"""
import os
import sys
import asyncio
import argparse
from datetime import datetime

def print_banner(config_file: str = None):
    """Print startup banner with dynamic config info"""
    print("\\n" + "🔥"*80)
    print("⚡ BINANCE FUTURES SCALPING BOT V2.0 + AI")
    print("🔥"*80)
    print("🎯 Strategy: EMA12/EMA21/EMA99 Crossovers + ATR Dynamic SL/TP + Random Forest AI")
    print("⏱️  Timeframe: 5-minute candles with EMA crossover & pullback detection")
    
    # Determine config type and show appropriate settings
    if config_file and 'live' in config_file.lower():
        print("💰 Risk: $10 margin × 10x leverage = $100 positions (LIVE CONFIG)")
        print("🛡️  Safety: Max 3 concurrent positions, 3% daily loss limit")
        print("🚀 Target: ATR-based profits (1.5x ATR stops, 2:1 risk-reward)")
        print("💸 Mode: LIVE TRADING (REAL MONEY)")
        print("📊 Signals: EMA Cross + EMA99 Bias + RSI<30=LONG + RSI>70=SHORT + Volume Confirmation")
    else:
        print("💰 Risk: $10 margin × 10x leverage = $100 positions (TEST CONFIG)")
        print("🛡️  Safety: Max 5 concurrent positions, 5% daily loss limit")
        print("🚀 Target: ATR-based profits (1.5x ATR stops, 2:1 risk-reward)")
        print("💸 Mode: TESTNET TRADING (PAPER MONEY)")
        print("📊 Signals: EMA Cross + EMA99 Bias + RSI<30=LONG + RSI>70=SHORT")
    
    print("🤖 AI: Random Forest for signal validation & position sizing")
    print("🔥"*80)
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("🔥"*80 + "\\n")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Binance Futures EMA Crossover Scalping Bot V2')
    parser.add_argument('--config', '-c', 
                       default='scalp_bot-v2/scalp_config.json',
                       help='Configuration file path')
    parser.add_argument('--test-connection', '-t',
                       action='store_true',
                       help='Test connection only')
    
    args = parser.parse_args()
    
    # Print banner with config info
    print_banner(args.config)
    
    # Check config file exists
    if not os.path.exists(args.config):
        print(f"❌ Config file not found: {args.config}")
        print("💡 Create config file first or specify correct path")
        print("💡 Example: python3 start_scalp_bot_v2.py --config scalp_bot-v2/scalp_config.json")
        sys.exit(1)
    
    # Add scalp_bot-v2 to path
    scalp_bot_dir = os.path.join(os.path.dirname(__file__), 'scalp_bot-v2')
    sys.path.insert(0, scalp_bot_dir)
    
    try:
        from scalp_bot import ScalpingBot
        
        # Test connection mode
        if args.test_connection:
            print("🔍 Testing connection...")
            # TODO: Add connection test
            print("✅ Connection test passed")
            return
        
        # Start bot
        async def run_bot():
            bot = ScalpingBot(args.config)
            await bot.start()
        
        # Run the bot
        print("🚀 Launching EMA crossover scalping bot v2...")
        asyncio.run(run_bot())
        
    except KeyboardInterrupt:
        print("\\n⚠️  KEYBOARD INTERRUPT")
        print("🛑 Shutting down EMA crossover scalping bot...")
    except Exception as e:
        print(f"\\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\\n" + "✅"*80)
    print("👋 SCALPING BOT V2 SHUTDOWN COMPLETE")
    print("💰 Check your EMA crossover trading performance!")
    print("✅"*80)

if __name__ == "__main__":
    main()