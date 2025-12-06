"""
Real-time data processing module for live market data integration.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import asyncio
import threading
from collections import deque
import time
try:
    # Try relative imports (when run as module)
    from .websocket_client import websocket_client
    from .preprocessing import DataPreprocessor
    from .data_collection import DataCollector
except ImportError:
    # Fall back to absolute imports (when run directly)
    from websocket_client import websocket_client
    from preprocessing import DataPreprocessor
    from data_collection import DataCollector

class RealTimeDataProcessor:
    def __init__(self, max_buffer_size=1000):
        self.max_buffer_size = max_buffer_size
        self.live_data_buffers = {}  # symbol -> deque of data points
        self.preprocessor = DataPreprocessor()
        self.collector = DataCollector()
        self.data_listeners = []
        self.is_running = False
        self.update_interval = 1  # seconds

    def add_data_listener(self, listener):
        """Add a listener for processed data updates."""
        self.data_listeners.append(listener)

    def remove_data_listener(self, listener):
        """Remove a data listener."""
        if listener in self.data_listeners:
            self.data_listeners.remove(listener)

    def start_real_time_processing(self, symbols):
        """Start real-time data processing for given symbols."""
        if self.is_running:
            return
        
        self.is_running = True
        
        # Initialize buffers for each symbol
        for symbol in symbols:
            self.live_data_buffers[symbol] = deque(maxlen=self.max_buffer_size)
            
            # Load initial historical data
            self._load_initial_data(symbol)
        
        # Set up WebSocket callbacks
        async def websocket_callback(data):
            await self._process_live_data(data)
        
        websocket_client.add_data_callback(websocket_callback)
        
        # Subscribe to symbols
        for symbol in symbols:
            websocket_client.subscribe_symbol(symbol)
        
        # Start WebSocket in background thread
        websocket_thread = threading.Thread(target=websocket_client.start, daemon=True)
        websocket_thread.start()
        
        # Start periodic processing
        processing_thread = threading.Thread(target=self._periodic_processing, daemon=True)
        processing_thread.start()

    def stop_real_time_processing(self):
        """Stop real-time data processing."""
        self.is_running = False

    def _load_initial_data(self, symbol):
        """Load initial historical data for a symbol."""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            historical_data = self.collector.get_stock_data_yahoo(symbol, start_date, end_date)
            processed_data = self.preprocessor.clean_stock_data(historical_data)
            processed_data = self.preprocessor.add_technical_indicators(processed_data)
            
            # Convert to dict format for buffer
            for idx, row in processed_data.iterrows():
                data_point = {
                    'timestamp': idx,
                    'open': row.get('Open'),
                    'high': row.get('High'),
                    'low': row.get('Low'),
                    'close': row.get('Close'),
                    'volume': row.get('Volume'),
                    'source': 'historical'
                }
                self.live_data_buffers[symbol].append(data_point)
                
        except Exception as e:
            print(f"Error loading initial data for {symbol}: {e}")

    async def _process_live_data(self, data):
        """Process incoming live data from WebSocket."""
        symbol = data.get('symbol')
        if not symbol or symbol not in self.live_data_buffers:
            return
        
        # Convert to standardized format
        if data.get('type') == 'trade':
            data_point = {
                'timestamp': data.get('timestamp'),
                'close': data.get('price'),
                'volume': data.get('volume'),
                'source': 'live_trade'
            }
        elif data.get('type') == 'quote':
            data_point = {
                'timestamp': data.get('timestamp'),
                'bid': data.get('bid'),
                'ask': data.get('ask'),
                'bid_size': data.get('bid_size'),
                'ask_size': data.get('ask_size'),
                'source': 'live_quote'
            }
        else:
            return
        
        # Add to buffer
        self.live_data_buffers[symbol].append(data_point)

    def _periodic_processing(self):
        """Periodic processing of buffered data."""
        while self.is_running:
            try:
                for symbol, buffer in self.live_data_buffers.items():
                    if buffer:
                        # Get recent data for processing
                        recent_data = list(buffer)[-100:]  # Last 100 points
                        processed_data = self._process_recent_data(symbol, recent_data)
                        
                        # Notify listeners
                        for listener in self.data_listeners:
                            listener(symbol, processed_data)
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                print(f"Error in periodic processing: {e}")
                time.sleep(1)

    def _process_recent_data(self, symbol, recent_data):
        """Process recent data points and compute indicators."""
        if not recent_data:
            return {}
        
        # Convert to DataFrame for processing
        df = pd.DataFrame(recent_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
        
        # Add technical indicators if we have enough data
        if len(df) >= 50:
            df = self.preprocessor.add_technical_indicators(df)
        
        # Compute additional real-time metrics
        latest = df.iloc[-1] if not df.empty else {}
        
        processed = {
            'symbol': symbol,
            'latest_price': latest.get('close') or latest.get('bid'),
            'volume': latest.get('volume'),
            'timestamp': latest.name if hasattr(latest, 'name') else datetime.now(),
            'indicators': {
                'sma_20': df['SMA_20'].iloc[-1] if 'SMA_20' in df.columns else None,
                'sma_50': df['SMA_50'].iloc[-1] if 'SMA_50' in df.columns else None,
                'rsi': df['RSI'].iloc[-1] if 'RSI' in df.columns else None,
                'macd': df['MACD'].iloc[-1] if 'MACD' in df.columns else None,
            },
            'price_change': self._calculate_price_change(df),
            'volatility': self._calculate_volatility(df),
            'trend': self._determine_trend(df)
        }
        
        return processed

    def _calculate_price_change(self, df):
        """Calculate recent price change."""
        if len(df) < 2:
            return 0
        
        recent_prices = df['close'].dropna()
        if len(recent_prices) < 2:
            return 0
        
        current = recent_prices.iloc[-1]
        previous = recent_prices.iloc[-2]
        return ((current - previous) / previous) * 100 if previous != 0 else 0

    def _calculate_volatility(self, df):
        """Calculate recent volatility."""
        if len(df) < 10:
            return 0
        
        returns = df['close'].pct_change().dropna()
        if len(returns) < 10:
            return 0
        
        return returns.std() * np.sqrt(252)  # Annualized volatility

    def _determine_trend(self, df):
        """Determine current trend."""
        if len(df) < 20:
            return "insufficient_data"
        
        sma_20 = df['SMA_20'].iloc[-1] if 'SMA_20' in df.columns else None
        sma_50 = df['SMA_50'].iloc[-1] if 'SMA_50' in df.columns else None
        current_price = df['close'].iloc[-1]
        
        if sma_20 and sma_50:
            if current_price > sma_20 > sma_50:
                return "bullish"
            elif current_price < sma_20 < sma_50:
                return "bearish"
            else:
                return "sideways"
        else:
            return "unknown"

    def get_current_data(self, symbol):
        """Get current processed data for a symbol."""
        if symbol not in self.live_data_buffers:
            return {}
        
        buffer = self.live_data_buffers[symbol]
        recent_data = list(buffer)[-100:]
        return self._process_recent_data(symbol, recent_data)

    def get_historical_snapshot(self, symbol, minutes_back=60):
        """Get historical snapshot for the last N minutes."""
        if symbol not in self.live_data_buffers:
            return pd.DataFrame()
        
        buffer = self.live_data_buffers[symbol]
        cutoff_time = datetime.now() - timedelta(minutes=minutes_back)
        
        recent_data = [d for d in buffer if d['timestamp'] > cutoff_time]
        if not recent_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(recent_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
        
        return df

# Global instance
real_time_processor = RealTimeDataProcessor()

if __name__ == "__main__":
    # Example usage
    def data_listener(symbol, data):
        print(f"Update for {symbol}: {data['latest_price']}")
    
    processor = RealTimeDataProcessor()
    processor.add_data_listener(data_listener)
    processor.start_real_time_processing(['AAPL'])
    
    # Run for a bit
    import time
    time.sleep(10)
    processor.stop_real_time_processing()