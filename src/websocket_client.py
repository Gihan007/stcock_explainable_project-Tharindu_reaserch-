"""
WebSocket client for real-time market data connections.
"""

import asyncio
import json
import websockets
import finnhub
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

class WebSocketClient:
    def __init__(self):
        self.finnhub_key = os.getenv('FINNHUB_API_KEY')
        self.finnhub_client = finnhub.Client(api_key=self.finnhub_key) if self.finnhub_key else None
        self.websocket_url = "wss://ws.finnhub.io?token=" + (self.finnhub_key or "")
        self.connected = False
        self.subscribed_symbols = set()
        self.data_callbacks = []

    def add_data_callback(self, callback):
        """Add a callback function to handle incoming data."""
        self.data_callbacks.append(callback)

    def remove_data_callback(self, callback):
        """Remove a callback function."""
        if callback in self.data_callbacks:
            self.data_callbacks.remove(callback)

    async def connect(self):
        """Establish WebSocket connection."""
        try:
            async with websockets.connect(self.websocket_url) as websocket:
                self.connected = True
                print("WebSocket connected to Finnhub")
                
                # Subscribe to symbols
                for symbol in self.subscribed_symbols:
                    await self._subscribe(websocket, symbol)
                
                async for message in websocket:
                    data = json.loads(message)
                    await self._handle_message(data)
                    
        except Exception as e:
            print(f"WebSocket connection error: {e}")
            self.connected = False

    async def _subscribe(self, websocket, symbol):
        """Subscribe to a symbol."""
        subscribe_message = {
            "type": "subscribe",
            "symbol": symbol
        }
        await websocket.send(json.dumps(subscribe_message))
        print(f"Subscribed to {symbol}")

    async def _unsubscribe(self, websocket, symbol):
        """Unsubscribe from a symbol."""
        unsubscribe_message = {
            "type": "unsubscribe",
            "symbol": symbol
        }
        await websocket.send(json.dumps(unsubscribe_message))
        print(f"Unsubscribed from {symbol}")

    async def _handle_message(self, data):
        """Handle incoming WebSocket message."""
        if data.get("type") == "trade":
            for trade in data.get("data", []):
                # Process trade data
                processed_data = {
                    "symbol": trade.get("s"),
                    "price": trade.get("p"),
                    "volume": trade.get("v"),
                    "timestamp": datetime.fromtimestamp(trade.get("t", 0) / 1000),
                    "type": "trade"
                }
                # Call all registered callbacks
                for callback in self.data_callbacks:
                    await callback(processed_data)
        
        elif data.get("type") == "quote":
            for quote in data.get("data", []):
                processed_data = {
                    "symbol": quote.get("s"),
                    "bid": quote.get("bp"),
                    "ask": quote.get("ap"),
                    "bid_size": quote.get("bs"),
                    "ask_size": quote.get("as"),
                    "timestamp": datetime.fromtimestamp(quote.get("t", 0) / 1000),
                    "type": "quote"
                }
                for callback in self.data_callbacks:
                    await callback(processed_data)

    def subscribe_symbol(self, symbol):
        """Add symbol to subscription list."""
        self.subscribed_symbols.add(symbol.upper())

    def unsubscribe_symbol(self, symbol):
        """Remove symbol from subscription list."""
        self.subscribed_symbols.discard(symbol.upper())

    def start(self):
        """Start the WebSocket client in a background task."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self.connect())

    async def get_historical_data(self, symbol, resolution="D", count=100):
        """Get historical data using Finnhub REST API."""
        if not self.finnhub_client:
            return None
        
        try:
            # Get current timestamp
            to_time = int(datetime.now().timestamp())
            from_time = to_time - (count * 24 * 60 * 60)  # Approximate days
            
            data = self.finnhub_client.stock_candles(symbol, resolution, from_time, to_time)
            return data
        except Exception as e:
            print(f"Error fetching historical data: {e}")
            return None

# Singleton instance
websocket_client = WebSocketClient()

if __name__ == "__main__":
    # Example usage
    async def print_data(data):
        print(f"Received: {data}")

    client = WebSocketClient()
    client.add_data_callback(print_data)
    client.subscribe_symbol("AAPL")
    
    # Note: This is just for testing. In production, use the threaded approach
    print("WebSocket client example - use threaded connection for production")