import octobot_trading.modes as trading_modes
import octobot_trading.enums as trading_enums
import octobot_commons.enums as commons_enums
import octobot_commons.tentacles_management as tentacles_management
import numpy as np
import pandas as pd

class SMCReversalStrategy(trading_modes.AbstractTradingMode):
    MODE_PRODUCER_CLASSES = []  # No evaluators needed - pure price action
    
    def __init__(self, config, exchange_manager):
        super().__init__(config, exchange_manager)
        
        # Strategy state variables
        self.valid_h4_fvgs = []
        self.active_h4_raid = None
        self.pending_orders = {}
        self.current_position = None
        
        # Configuration from your strategy
        self.h4_fvg_atr_threshold = 0.08  # 8% of ATR
        self.h1_fvg_atr_threshold = 0.027  # 2.7% of ATR
        self.atr_period = 42  # 7-day H4 (7*6 periods)
        self.risk_per_trade = 0.01  # 1% account risk
        self.rr_ratio = 1.2  # 1:1.2 risk-reward
        self.sl_buffer_ticks = 30
        
    async def create_producers(self) -> list:
        # No TA evaluators - we calculate FVGs directly
        return []
    
    async def start(self):
        # Called when strategy starts
        await super().start()
        # Subscribe to H4 and H1 candle updates
        await self.subscribe_to_time_frames(['4h', '1h'])
    
    async def on_candle_close(self, symbol, time_frame):
        """Main strategy loop - called on each candle close"""
        if time_frame == '4h':
            await self.process_h4_candle(symbol)
        elif time_frame == '1h' and self.active_h4_raid:
            await self.process_h1_candle(symbol)
    
    async def process_h4_candle(self, symbol):
        """H4 FVG detection and raid monitoring"""
        candles = await self.get_candles(symbol, '4h', limit=50)
        atr_7d = self.calculate_atr(candles, self.atr_period)
        
        # 1. Detect new H4 FVGs
        new_fvg = self.detect_fvg(candles, atr_7d, self.h4_fvg_atr_threshold)
        if new_fvg:
            self.valid_h4_fvgs.append(new_fvg)
        
        # 2. Check for invalidation (body fully crosses)
        self.check_fvg_invalidation(candles)
        
        # 3. Check for raids on valid FVGs
        for fvg in self.valid_h4_fvgs:
            if self.check_raid(candles[-1], fvg):
                self.active_h4_raid = fvg
                self.logger.info(f"H4 Raid detected on {fvg['direction']} FVG")
                break
    
    async def process_h1_candle(self, symbol):
        """H1 FVG confirmation and entry logic"""
        if not self.active_h4_raid or self.current_position:
            return
        
        candles = await self.get_candles(symbol, '1h', limit=20)
        h4_candles = await self.get_candles(symbol, '4h', limit=50)
        atr_7d = self.calculate_atr(h4_candles, self.atr_period)
        
        # Detect H1 FVG in raid direction
        h1_fvg = self.detect_fvg(
            candles, 
            atr_7d, 
            self.h1_fvg_atr_threshold,
            direction=self.active_h4_raid['direction']
        )
        
        if h1_fvg:
            await self.place_entry_order(symbol, h1_fvg, atr_7d)
    
    def detect_fvg(self, candles, atr, threshold, direction=None):
        """SMC Fair Value Gap detection"""
        if len(candles) < 3:
            return None
        
        c3, c2, c1 = candles[-3], candles[-2], candles[-1]
        
        # Bullish FVG: gap between c3 high and c1 low
        bullish_gap = c1['low'] - c3['high']
        # Bearish FVG: gap between c3 low and c1 high
        bearish_gap = c3['low'] - c1['high']
        
        min_gap = atr * threshold
        
        if direction != 'short' and bullish_gap > min_gap:
            return {
                'direction': 'long',
                'high': c1['low'],
                'low': c3['high'],
                'size': bullish_gap,
                'timestamp': c1['timestamp']
            }
        elif direction != 'long' and bearish_gap > min_gap:
            return {
                'direction': 'short',
                'high': c3['low'],
                'low': c1['high'],
                'size': bearish_gap,
                'timestamp': c1['timestamp']
            }
        
        return None
    
    def check_raid(self, candle, fvg):
        """Check if candle raided FVG without full body cross"""
        entered = (fvg['low'] < candle['low'] < fvg['high'] or 
                   fvg['low'] < candle['high'] < fvg['high'])
        
        body_low = min(candle['open'], candle['close'])
        body_high = max(candle['open'], candle['close'])
        full_cross = body_low < fvg['low'] and body_high > fvg['high']
        
        return entered and not full_cross
    
    def check_fvg_invalidation(self, candles):
        """Remove FVGs that are fully crossed by candle body"""
        candle = candles[-1]
        body_low = min(candle['open'], candle['close'])
        body_high = max(candle['open'], candle['close'])
        
        self.valid_h4_fvgs = [
            fvg for fvg in self.valid_h4_fvgs
            if not (body_low < fvg['low'] and body_high > fvg['high'])
        ]
    
    def calculate_atr(self, candles, period):
        """Calculate Average True Range"""
        highs = np.array([c['high'] for c in candles])
        lows = np.array([c['low'] for c in candles])
        closes = np.array([c['close'] for c in candles])
        
        tr1 = highs - lows
        tr2 = np.abs(highs - np.roll(closes, 1))
        tr3 = np.abs(lows - np.roll(closes, 1))
        
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = np.mean(tr[-period:])
        
        return atr
    
    async def place_entry_order(self, symbol, h1_fvg, atr):
        """Place limit order at H1 FVG midpoint with SL/TP"""
        entry_price = (h1_fvg['high'] + h1_fvg['low']) / 2
        
        # Calculate SL based on H4 FVG
        if h1_fvg['direction'] == 'long':
            sl_price = self.active_h4_raid['low'] - (0.1 * self.sl_buffer_ticks)
        else:
            sl_price = self.active_h4_raid['high'] + (0.1 * self.sl_buffer_ticks)
        
        sl_distance = abs(entry_price - sl_price)
        tp_distance = sl_distance * self.rr_ratio
        
        tp_price = entry_price + tp_distance if h1_fvg['direction'] == 'long' else entry_price - tp_distance
        
        # Position sizing: 1% account risk
        account_balance = await self.get_account_balance()
        risk_amount = account_balance * self.risk_per_trade
        position_size = risk_amount / sl_distance
        
        # Place order through OctoBot API
        await self.create_limit_order(
            symbol=symbol,
            side=trading_enums.TradeOrderSide.BUY if h1_fvg['direction'] == 'long' else trading_enums.TradeOrderSide.SELL,
            quantity=position_size,
            price=entry_price,
            stop_loss=sl_price,
            take_profit=tp_price
        )
        
        self.active_h4_raid = None  # Reset after entry
