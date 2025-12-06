"""
Market Microstructure Analysis Module
Advanced order flow and market impact analysis for professional trading
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MarketMicrostructureAnalyzer:
    def __init__(self):
        self.order_book_depth = 10  # Levels to analyze

    def analyze_order_flow(self, ticker, intraday_data):
        """Analyze order flow patterns and market maker activity."""
        if intraday_data is None or intraday_data.empty:
            return self._get_empty_order_flow_analysis()

        # Calculate key microstructure metrics
        analysis = {
            'order_imbalance': self._calculate_order_imbalance(intraday_data),
            'market_maker_activity': self._analyze_market_maker_activity(intraday_data),
            'liquidity_analysis': self._assess_liquidity_conditions(intraday_data),
            'price_impact': self._measure_price_impact(intraday_data),
            'trading_volume_profile': self._analyze_volume_profile(intraday_data),
            'momentum_indicators': self._calculate_momentum_indicators(intraday_data)
        }

        return analysis

    def _calculate_order_imbalance(self, data):
        """Calculate buy vs sell pressure."""
        # VWAP-based order imbalance
        vwap = (data['Close'] * data['Volume']).cumsum() / data['Volume'].cumsum()

        # Price relative to VWAP indicates directional pressure
        price_vwap_ratio = data['Close'] / vwap

        # Volume-weighted price momentum
        returns = data['Close'].pct_change()
        volume_weighted_momentum = (returns * data['Volume']).rolling(20).mean()

        imbalance_score = price_vwap_ratio.rolling(10).mean() * volume_weighted_momentum.rolling(10).mean()

        return {
            'current_imbalance': float(imbalance_score.iloc[-1]) if not imbalance_score.empty else 0,
            'imbalance_trend': 'bullish' if float(imbalance_score.iloc[-1]) > 0.001 else 'bearish' if float(imbalance_score.iloc[-1]) < -0.001 else 'neutral',
            'imbalance_strength': abs(float(imbalance_score.iloc[-1])) * 100
        }

    def _analyze_market_maker_activity(self, data):
        """Analyze market maker behavior patterns."""
        # Calculate spread and quote frequency
        high_low_spread = (data['High'] - data['Low']) / data['Close']

        # Realized volatility (proxy for market maker hedging)
        returns = data['Close'].pct_change()
        realized_vol = returns.rolling(20).std() * np.sqrt(252)

        # Volume concentration (large trades vs small)
        volume_ma = data['Volume'].rolling(20).mean()
        volume_ratio = data['Volume'] / volume_ma

        # Market maker activity score
        activity_score = (high_low_spread * volume_ratio).rolling(10).mean()

        return {
            'market_maker_presence': 'high' if float(activity_score.iloc[-1]) > 0.02 else 'low',
            'hedging_pressure': float(realized_vol.iloc[-1]) if not realized_vol.empty else 0,
            'liquidity_providing': 'active' if float(volume_ratio.iloc[-1]) > 1.5 else 'passive'
        }

    def _assess_liquidity_conditions(self, data):
        """Assess market liquidity and trading costs."""
        # Bid-ask spread proxy using high-low range
        spread_proxy = ((data['High'] - data['Low']) / data['Close']).rolling(20).mean()

        # Market depth proxy using volume consistency
        volume_std = data['Volume'].rolling(20).std()
        volume_mean = data['Volume'].rolling(20).mean()
        volume_coefficient = volume_std / volume_mean

        # Turnover ratio (volume relative to market cap proxy)
        price_volume_ratio = (data['Close'] * data['Volume']).rolling(20).mean()

        liquidity_score = 1 / (1 + spread_proxy + volume_coefficient)

        return {
            'liquidity_score': float(liquidity_score.iloc[-1]) if not liquidity_score.empty else 0.5,
            'trading_cost_estimate': float(spread_proxy.iloc[-1]) * 10000 if not spread_proxy.empty else 0,  # In basis points
            'market_depth': 'deep' if float(volume_coefficient.iloc[-1]) < 0.5 else 'shallow'
        }

    def _measure_price_impact(self, data):
        """Measure price impact of trades."""
        # Kyle's lambda (price impact coefficient)
        returns = data['Close'].pct_change()
        volume = data['Volume']

        # Estimate price impact as covariance of returns and volume
        try:
            impact_coefficient = abs(np.cov(returns[1:], volume[1:])[0,1] / np.var(volume[1:]))
        except:
            impact_coefficient = 0

        # Temporary vs permanent price impact
        short_term_impact = returns.rolling(5).std()
        long_term_impact = returns.rolling(20).std()

        return {
            'kyle_lambda': impact_coefficient,
            'temporary_impact': float(short_term_impact.iloc[-1]) if not short_term_impact.empty else 0,
            'permanent_impact': float(long_term_impact.iloc[-1]) if not long_term_impact.empty else 0,
            'impact_ratio': (float(short_term_impact.iloc[-1]) / float(long_term_impact.iloc[-1])) if (not long_term_impact.empty and float(long_term_impact.iloc[-1]) != 0) else 0
        }

    def _analyze_volume_profile(self, data):
        """Analyze volume distribution throughout the day."""
        try:
            # Ensure we have 1D data for pd.cut
            close_prices = data['Close'].values.flatten() if hasattr(data['Close'], 'values') else data['Close']

            # Volume profile by price levels
            price_bins = pd.cut(close_prices, bins=10)
            volume_profile = data.groupby(price_bins)['Volume'].sum()

            # Point of Control (POC) - price level with highest volume
            poc_price = volume_profile.idxmax()

            # Value Area (70% of volume)
            total_volume = volume_profile.sum()
            if total_volume > 0:
                cumulative_volume = volume_profile.sort_values(ascending=False).cumsum()
                value_area_mask = cumulative_volume <= total_volume * 0.7
                if value_area_mask.any():
                    value_area_end = cumulative_volume[value_area_mask].index[-1]
                else:
                    value_area_end = cumulative_volume.index[-1]
            else:
                value_area_end = poc_price

            return {
                'point_of_control': poc_price.mid if hasattr(poc_price, 'mid') else float(poc_price) if hasattr(poc_price, '__float__') else 0,
                'value_area_high': value_area_end.right if hasattr(value_area_end, 'right') else float(value_area_end) if hasattr(value_area_end, '__float__') else 0,
                'volume_concentration': float(volume_profile.max() / volume_profile.sum()) if volume_profile.sum() > 0 else 0,
                'profile_shape': 'normal' if (len(volume_profile) > 1 and float(volume_profile.std()) < float(volume_profile.mean())) else 'irregular'
            }
        except Exception as e:
            # Return safe defaults if analysis fails
            return {
                'point_of_control': float(data['Close'].iloc[-1]) if not data.empty else 0,
                'value_area_high': float(data['Close'].iloc[-1]) if not data.empty else 0,
                'volume_concentration': 0.5,
                'profile_shape': 'unknown'
            }

    def _calculate_momentum_indicators(self, data):
        """Calculate advanced momentum indicators."""
        returns = data['Close'].pct_change()

        # Chande Momentum Oscillator
        gains = returns.where(returns > 0, 0).rolling(10).sum()
        losses = -returns.where(returns < 0, 0).rolling(10).sum()
        cmo = 100 * (gains - losses) / (gains + losses)

        # Volume-weighted RSI
        volume_weighted_rsi = self._volume_weighted_rsi(data)

        # Momentum divergence
        price_momentum = returns.rolling(14).mean()
        volume_momentum = data['Volume'].pct_change().rolling(14).mean()
        divergence = price_momentum - volume_momentum

        return {
            'chande_momentum': float(cmo.iloc[-1]) if not cmo.empty else 0,
            'volume_weighted_rsi': volume_weighted_rsi,
            'momentum_divergence': float(divergence.iloc[-1]) if not divergence.empty else 0,
            'momentum_signal': 'bullish' if (not cmo.empty and float(cmo.iloc[-1]) > 50) else 'bearish'
        }

    def _volume_weighted_rsi(self, data):
        """Calculate RSI weighted by volume."""
        returns = data['Close'].pct_change()
        volume = data['Volume']

        gains = returns.where(returns > 0, 0) * volume
        losses = -returns.where(returns < 0, 0) * volume

        avg_gain = gains.rolling(14).mean()
        avg_loss = losses.rolling(14).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return float(rsi.iloc[-1]) if not rsi.empty else 50

    def _get_empty_order_flow_analysis(self):
        """Return default analysis when no data available."""
        return {
            'order_imbalance': {'current_imbalance': 0, 'imbalance_trend': 'neutral', 'imbalance_strength': 0},
            'market_maker_activity': {'market_maker_presence': 'unknown', 'hedging_pressure': 0, 'liquidity_providing': 'unknown'},
            'liquidity_analysis': {'liquidity_score': 0.5, 'trading_cost_estimate': 0, 'market_depth': 'unknown'},
            'price_impact': {'kyle_lambda': 0, 'temporary_impact': 0, 'permanent_impact': 0, 'impact_ratio': 0},
            'trading_volume_profile': {'point_of_control': 0, 'value_area_high': 0, 'volume_concentration': 0, 'profile_shape': 'unknown'},
            'momentum_indicators': {'chande_momentum': 0, 'volume_weighted_rsi': 50, 'momentum_divergence': 0, 'momentum_signal': 'neutral'}
        }

    def generate_trading_signals(self, analysis):
        """Generate actionable trading signals from microstructure analysis."""
        signals = []

        # Order imbalance signals
        imbalance = analysis['order_imbalance']
        if imbalance['imbalance_strength'] > 2.0:
            if imbalance['imbalance_trend'] == 'bullish':
                signals.append({
                    'type': 'BUY',
                    'strength': 'strong',
                    'reason': f'Strong bullish order imbalance ({imbalance["imbalance_strength"]:.1f}) indicates buying pressure'
                })
            elif imbalance['imbalance_trend'] == 'bearish':
                signals.append({
                    'type': 'SELL',
                    'strength': 'strong',
                    'reason': f'Strong bearish order imbalance ({imbalance["imbalance_strength"]:.1f}) indicates selling pressure'
                })

        # Liquidity signals
        liquidity = analysis['liquidity_analysis']
        if liquidity['liquidity_score'] < 0.3:
            signals.append({
                'type': 'CAUTION',
                'strength': 'high',
                'reason': f'Low liquidity (score: {liquidity["liquidity_score"]:.2f}) may cause slippage'
            })

        # Momentum signals
        momentum = analysis['momentum_indicators']
        if abs(momentum['chande_momentum']) > 70:
            direction = 'bullish' if momentum['chande_momentum'] > 70 else 'bearish'
            signals.append({
                'type': 'MOMENTUM',
                'strength': 'strong',
                'reason': f'Extreme {direction} momentum (CMO: {momentum["chande_momentum"]:.1f})'
            })

        return signals