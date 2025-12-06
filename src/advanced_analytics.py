"""
Advanced Analytics Dashboard
Provides comprehensive analytics, custom indicators, and research tools for professional trading
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import streamlit as st
import ta
from scipy import stats
from scipy.signal import find_peaks
import warnings
from typing import Dict, List, Optional, Tuple, Callable
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CustomIndicator:
    """Base class for custom technical indicators"""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate the indicator - to be implemented by subclasses"""
        raise NotImplementedError


class IchimokuCloud(CustomIndicator):
    """Ichimoku Cloud indicator"""

    def __init__(self, tenkan_period: int = 9, kijun_period: int = 26,
                 senkou_span_b_period: int = 52, displacement: int = 26):
        super().__init__("Ichimoku Cloud", "Advanced trend-following indicator")
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_span_b_period = senkou_span_b_period
        self.displacement = displacement

    def calculate(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate Ichimoku components"""
        high = data['High']
        low = data['Low']
        close = data['Close']

        # Tenkan-sen (Conversion Line)
        tenkan_high = high.rolling(window=self.tenkan_period).max()
        tenkan_low = low.rolling(window=self.tenkan_period).min()
        tenkan_sen = (tenkan_high + tenkan_low) / 2

        # Kijun-sen (Base Line)
        kijun_high = high.rolling(window=self.kijun_period).max()
        kijun_low = low.rolling(window=self.kijun_period).min()
        kijun_sen = (kijun_high + kijun_low) / 2

        # Senkou Span A (Leading Span A)
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(self.displacement)

        # Senkou Span B (Leading Span B)
        senkou_high = high.rolling(window=self.senkou_span_b_period).max()
        senkou_low = low.rolling(window=self.senkou_span_b_period).min()
        senkou_span_b = ((senkou_high + senkou_low) / 2).shift(self.displacement)

        # Chikou Span (Lagging Span)
        chikou_span = close.shift(-self.displacement)

        return {
            'tenkan_sen': tenkan_sen,
            'kijun_sen': kijun_sen,
            'senkou_span_a': senkou_span_a,
            'senkou_span_b': senkou_span_b,
            'chikou_span': chikou_span
        }


class VolumeProfile(CustomIndicator):
    """Volume Profile indicator"""

    def __init__(self, bins: int = 50):
        super().__init__("Volume Profile", "Shows volume distribution across price levels")
        self.bins = bins

    def calculate(self, data: pd.DataFrame, lookback_periods: int = 100) -> Dict[str, pd.Series]:
        """Calculate volume profile"""
        close = data['Close']
        volume = data['Volume']

        # Calculate price bins
        price_min = close.rolling(lookback_periods).min()
        price_max = close.rolling(lookback_periods).max()

        volume_profile = {}

        for i in range(len(data)):
            if i < lookback_periods:
                continue

            # Get data for the lookback period
            period_data = data.iloc[i-lookback_periods:i+1]
            period_close = period_data['Close']
            period_volume = period_data['Volume']

            # Create price bins
            bins = np.linspace(period_close.min(), period_close.max(), self.bins)

            # Calculate volume in each bin
            bin_volume = np.zeros(self.bins - 1)
            for j in range(len(period_data)):
                price = period_close.iloc[j]
                vol = period_volume.iloc[j]

                # Find which bin this price falls into
                bin_idx = np.digitize(price, bins) - 1
                if 0 <= bin_idx < len(bin_volume):
                    bin_volume[bin_idx] += vol

            # Find the bin with maximum volume (Point of Control)
            poc_idx = np.argmax(bin_volume)
            poc_price = bins[poc_idx]

            volume_profile[data.index[i]] = poc_price

        return {'poc': pd.Series(volume_profile)}


class MarketRegimeDetector(CustomIndicator):
    """Detects market regime (trending vs ranging)"""

    def __init__(self, lookback: int = 20, threshold: float = 0.7):
        super().__init__("Market Regime", "Detects trending vs ranging markets")
        self.lookback = lookback
        self.threshold = threshold

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate market regime indicator"""
        close = data['Close']

        # Calculate returns
        returns = close.pct_change()

        # Calculate volatility (standard deviation of returns)
        volatility = returns.rolling(self.lookback).std()

        # Calculate trend strength (absolute cumulative returns)
        trend_strength = abs(close / close.shift(self.lookback) - 1)

        # Normalize indicators
        vol_norm = (volatility - volatility.rolling(50).min()) / (volatility.rolling(50).max() - volatility.rolling(50).min())
        trend_norm = (trend_strength - trend_strength.rolling(50).min()) / (trend_strength.rolling(50).max() - trend_strength.rolling(50).min())

        # Market regime: 1 = trending, 0 = ranging
        regime = np.where(trend_norm > self.threshold, 1, 0)

        return pd.Series(regime, index=data.index, name='market_regime')


class AdvancedAnalytics:
    """Advanced analytics and research tools"""

    def __init__(self):
        self.indicators = {}
        self._register_default_indicators()

    def _register_default_indicators(self):
        """Register default custom indicators"""
        self.indicators['ichimoku'] = IchimokuCloud()
        self.indicators['volume_profile'] = VolumeProfile()
        self.indicators['market_regime'] = MarketRegimeDetector()

    def add_custom_indicator(self, name: str, indicator: CustomIndicator):
        """Add a custom indicator"""
        self.indicators[name] = indicator

    def calculate_indicator(self, name: str, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate a specific indicator"""
        if name not in self.indicators:
            raise ValueError(f"Indicator '{name}' not found")

        return self.indicators[name].calculate(data)

    def detect_support_resistance(self, data: pd.DataFrame, lookback: int = 50,
                                min_prominence: float = 0.01) -> Dict[str, pd.Series]:
        """Detect support and resistance levels using peak detection"""
        close = data['Close']

        # Find peaks (resistance) and troughs (support)
        peaks, _ = find_peaks(close.values, distance=10, prominence=min_prominence * close.mean())
        troughs, _ = find_peaks(-close.values, distance=10, prominence=min_prominence * close.mean())

        # Create series with support/resistance levels
        support_levels = pd.Series(index=data.index, dtype=float)
        resistance_levels = pd.Series(index=data.index, dtype=float)

        # Fill with detected levels (using rolling window approach)
        for i in range(len(data)):
            window_start = max(0, i - lookback)
            window_data = close.iloc[window_start:i+1]

            # Find peaks and troughs in current window
            window_peaks, _ = find_peaks(window_data.values, distance=5, prominence=min_prominence * window_data.mean())
            window_troughs, _ = find_peaks(-window_data.values, distance=5, prominence=min_prominence * window_data.mean())

            if len(window_peaks) > 0:
                resistance_levels.iloc[i] = window_data.iloc[window_peaks[-1]]
            if len(window_troughs) > 0:
                support_levels.iloc[i] = window_data.iloc[window_troughs[-1]]

        return {
            'support': support_levels,
            'resistance': resistance_levels
        }

    def calculate_correlation_matrix(self, assets_data: Dict[str, pd.DataFrame],
                                   method: str = 'pearson') -> pd.DataFrame:
        """Calculate correlation matrix between multiple assets"""
        # Extract closing prices
        closes = {}
        for asset, data in assets_data.items():
            closes[asset] = data['Close']

        # Create DataFrame with all assets
        price_df = pd.DataFrame(closes)

        # Calculate correlation
        corr_matrix = price_df.corr(method=method)

        return corr_matrix

    def perform_cointegration_test(self, asset1_data: pd.DataFrame,
                                 asset2_data: pd.DataFrame) -> Dict:
        """Test for cointegration between two assets"""
        asset1_close = asset1_data['Close']
        asset2_close = asset2_data['Close']

        # Align data by date
        common_index = asset1_close.index.intersection(asset2_close.index)
        asset1_aligned = asset1_close.loc[common_index]
        asset2_aligned = asset2_close.loc[common_index]

        # Perform Engle-Granger cointegration test
        from statsmodels.tsa.stattools import coint

        score, p_value, crit_values = coint(asset1_aligned, asset2_aligned)

        return {
            'test_statistic': score,
            'p_value': p_value,
            'critical_values': crit_values,
            'is_cointegrated': p_value < 0.05,
            'confidence_level': '5%' if p_value < 0.05 else ('10%' if p_value < 0.10 else 'None')
        }

    def calculate_beta(self, asset_data: pd.DataFrame, benchmark_data: pd.DataFrame,
                      window: int = 252) -> pd.Series:
        """Calculate beta relative to benchmark"""
        asset_returns = asset_data['Close'].pct_change()
        benchmark_returns = benchmark_data['Close'].pct_change()

        # Align data
        common_index = asset_returns.index.intersection(benchmark_returns.index)
        asset_ret_aligned = asset_returns.loc[common_index]
        bench_ret_aligned = benchmark_returns.loc[common_index]

        # Calculate rolling beta
        beta = pd.Series(index=common_index, dtype=float)

        for i in range(window, len(common_index)):
            window_asset = asset_ret_aligned.iloc[i-window:i]
            window_bench = bench_ret_aligned.iloc[i-window:i]

            # Calculate covariance and variance
            covariance = window_asset.cov(window_bench)
            variance = window_bench.var()

            if variance > 0:
                beta.iloc[i] = covariance / variance

        return beta

    def detect_divergence(self, price_data: pd.DataFrame, indicator_data: pd.Series,
                         lookback: int = 20) -> pd.Series:
        """Detect bullish/bearish divergence between price and indicator"""
        price = price_data['Close']

        # Calculate slopes for price and indicator
        price_slope = price.diff(lookback) / lookback
        indicator_slope = indicator_data.diff(lookback) / lookback

        # Detect divergence
        divergence = pd.Series(index=price.index, dtype=int)

        # Bullish divergence: price making lower lows, indicator making higher lows
        price_lows = (price == price.rolling(lookback*2, center=True).min())
        indicator_lows = (indicator_data == indicator_data.rolling(lookback*2, center=True).min())

        bullish_div = price_lows & ~indicator_lows
        divergence[bullish_div] = 1  # Bullish

        # Bearish divergence: price making higher highs, indicator making lower highs
        price_highs = (price == price.rolling(lookback*2, center=True).max())
        indicator_highs = (indicator_data == indicator_data.rolling(lookback*2, center=True).max())

        bearish_div = ~price_highs & indicator_highs
        divergence[bearish_div] = -1  # Bearish

        return divergence


class AdvancedDashboard:
    """Advanced analytics dashboard with interactive visualizations"""

    def __init__(self):
        self.analytics = AdvancedAnalytics()

    def create_multi_timeframe_analysis(self, data: pd.DataFrame, ticker: str) -> go.Figure:
        """Create multi-timeframe analysis chart"""
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=('Price & Ichimoku', 'Volume', 'RSI', 'MACD'),
            row_heights=[0.5, 0.2, 0.15, 0.15]
        )

        # Main price chart with Ichimoku
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ), row=1, col=1)

        # Add Ichimoku Cloud
        ichimoku = self.analytics.calculate_indicator('ichimoku', data)
        fig.add_trace(go.Scatter(
            x=data.index, y=ichimoku['tenkan_sen'],
            line=dict(color='blue', width=1),
            name='Tenkan-sen'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=data.index, y=ichimoku['kijun_sen'],
            line=dict(color='red', width=1),
            name='Kijun-sen'
        ), row=1, col=1)

        # Cloud
        fig.add_trace(go.Scatter(
            x=data.index, y=ichimoku['senkou_span_a'],
            fill=None, mode='lines', line_color='rgba(0,255,0,0.3)',
            name='Senkou A'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=data.index, y=ichimoku['senkou_span_b'],
            fill='tonexty', mode='lines', line_color='rgba(255,0,0,0.3)',
            name='Senkou B'
        ), row=1, col=1)

        # Volume
        fig.add_trace(go.Bar(
            x=data.index, y=data['Volume'],
            name='Volume',
            marker_color='rgba(0,0,255,0.5)'
        ), row=2, col=1)

        # RSI
        if 'RSI' in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index, y=data['RSI'],
                line=dict(color='purple', width=1),
                name='RSI'
            ), row=3, col=1)

            # Add RSI levels
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

        # MACD
        if all(col in data.columns for col in ['MACD', 'MACD_signal', 'MACD_hist']):
            fig.add_trace(go.Scatter(
                x=data.index, y=data['MACD'],
                line=dict(color='blue', width=1),
                name='MACD'
            ), row=4, col=1)

            fig.add_trace(go.Scatter(
                x=data.index, y=data['MACD_signal'],
                line=dict(color='red', width=1),
                name='Signal'
            ), row=4, col=1)

            fig.add_trace(go.Bar(
                x=data.index, y=data['MACD_hist'],
                name='Histogram',
                marker_color='rgba(0,255,0,0.5)'
            ), row=4, col=1)

        fig.update_layout(
            title=f'Advanced Analysis - {ticker}',
            xaxis_rangeslider_visible=False,
            height=800
        )

        return fig

    def create_correlation_heatmap(self, correlation_matrix: pd.DataFrame) -> go.Figure:
        """Create correlation heatmap"""
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu',
            zmid=0,
            text=np.round(correlation_matrix.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))

        fig.update_layout(
            title='Asset Correlation Matrix',
            height=600
        )

        return fig

    def create_regime_analysis_chart(self, data: pd.DataFrame, regime: pd.Series) -> go.Figure:
        """Create market regime analysis chart"""
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=('Price with Regime', 'Market Regime')
        )

        # Price chart
        fig.add_trace(go.Scatter(
            x=data.index, y=data['Close'],
            mode='lines',
            name='Price',
            line=dict(color='blue', width=2)
        ), row=1, col=1)

        # Color background based on regime
        trending_periods = regime == 1
        ranging_periods = regime == 0

        # Add regime background colors
        fig.add_trace(go.Scatter(
            x=data.index[trending_periods],
            y=data['Close'][trending_periods],
            mode='markers',
            marker=dict(color='green', size=1, opacity=0.3),
            name='Trending',
            showlegend=False
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=data.index[ranging_periods],
            y=data['Close'][ranging_periods],
            mode='markers',
            marker=dict(color='orange', size=1, opacity=0.3),
            name='Ranging',
            showlegend=False
        ), row=1, col=1)

        # Regime indicator
        colors = ['orange' if r == 0 else 'green' for r in regime]
        fig.add_trace(go.Bar(
            x=data.index,
            y=regime,
            marker_color=colors,
            name='Regime (0=Ranging, 1=Trending)',
            showlegend=True
        ), row=2, col=1)

        fig.update_layout(
            title='Market Regime Analysis',
            height=600
        )

        return fig

    def create_risk_parity_visualization(self, assets_data: Dict[str, pd.DataFrame],
                                       weights: Dict[str, float]) -> go.Figure:
        """Create risk parity visualization"""
        # Calculate returns and volatilities
        returns = {}
        volatilities = {}

        for asset, data in assets_data.items():
            asset_returns = data['Close'].pct_change().dropna()
            returns[asset] = asset_returns.mean() * 252  # Annualized
            volatilities[asset] = asset_returns.std() * np.sqrt(252)  # Annualized

        # Create risk contribution visualization
        assets = list(weights.keys())
        weights_list = [weights[a] for a in assets]
        vol_list = [volatilities[a] for a in assets]

        # Risk contribution = weight * volatility
        risk_contrib = [w * v for w, v in zip(weights_list, vol_list)]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Portfolio Weights', 'Risk Contribution'),
            specs=[[{'type': 'domain'}, {'type': 'domain'}]]
        )

        # Weights pie chart
        fig.add_trace(go.Pie(
            labels=assets,
            values=weights_list,
            name='Weights'
        ), row=1, col=1)

        # Risk contribution pie chart
        fig.add_trace(go.Pie(
            labels=assets,
            values=risk_contrib,
            name='Risk Contribution'
        ), row=1, col=2)

        fig.update_layout(
            title='Risk Parity Portfolio Analysis',
            height=500
        )

        return fig


def create_advanced_dashboard():
    """Create the main advanced analytics dashboard"""
    st.title("🚀 Advanced Analytics Dashboard")
    st.markdown("Professional trading tools and research analytics")

    # Initialize analytics
    dashboard = AdvancedDashboard()

    # Sidebar controls
    st.sidebar.header("Analysis Controls")

    analysis_type = st.sidebar.selectbox(
        "Analysis Type",
        ["Multi-Timeframe Analysis", "Correlation Analysis", "Market Regime",
         "Support/Resistance", "Cointegration Test", "Beta Analysis", "Risk Parity"]
    )

    # Ticker input
    ticker = st.sidebar.text_input("Primary Ticker", "AAPL").upper()

    # Date range
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=365))
    with col2:
        end_date = st.date_input("End Date", datetime.now())

    if st.sidebar.button("Run Analysis"):
        with st.spinner("Running advanced analysis..."):
            try:
                # Get data (simplified - would use actual data collector)
                from src.data_collection import DataCollector
                from src.preprocessing import DataPreprocessor

                collector = DataCollector()
                preprocessor = DataPreprocessor()

                data = collector.get_stock_data_yahoo(ticker, start_date, end_date)
                processed_data = preprocessor.clean_stock_data(data)
                processed_data = preprocessor.add_technical_indicators(processed_data)

                if analysis_type == "Multi-Timeframe Analysis":
                    st.subheader(f"Multi-Timeframe Analysis - {ticker}")
                    fig = dashboard.create_multi_timeframe_analysis(processed_data, ticker)
                    st.plotly_chart(fig, use_container_width=True)

                elif analysis_type == "Market Regime":
                    st.subheader(f"Market Regime Analysis - {ticker}")
                    regime = dashboard.analytics.calculate_indicator('market_regime', processed_data)
                    fig = dashboard.create_regime_analysis_chart(processed_data, regime['market_regime'])
                    st.plotly_chart(fig, use_container_width=True)

                elif analysis_type == "Support/Resistance":
                    st.subheader(f"Support & Resistance Levels - {ticker}")
                    sr_levels = dashboard.analytics.detect_support_resistance(processed_data)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=processed_data.index, y=processed_data['Close'],
                        mode='lines', name='Price'
                    ))

                    if sr_levels['support'].notna().any():
                        fig.add_trace(go.Scatter(
                            x=processed_data.index, y=sr_levels['support'],
                            mode='lines', name='Support',
                            line=dict(color='green', dash='dash')
                        ))

                    if sr_levels['resistance'].notna().any():
                        fig.add_trace(go.Scatter(
                            x=processed_data.index, y=sr_levels['resistance'],
                            mode='lines', name='Resistance',
                            line=dict(color='red', dash='dash')
                        ))

                    fig.update_layout(title=f'Support & Resistance - {ticker}', height=500)
                    st.plotly_chart(fig, use_container_width=True)

                elif analysis_type == "Correlation Analysis":
                    st.subheader("Asset Correlation Analysis")

                    # Get multiple assets
                    assets = st.sidebar.multiselect(
                        "Select Assets",
                        ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "SPY"],
                        default=["AAPL", "MSFT", "SPY"]
                    )

                    if len(assets) > 1:
                        assets_data = {}
                        for asset in assets:
                            asset_data = collector.get_stock_data_yahoo(asset, start_date, end_date)
                            asset_data = preprocessor.clean_stock_data(asset_data)
                            assets_data[asset] = asset_data

                        corr_matrix = dashboard.analytics.calculate_correlation_matrix(assets_data)
                        fig = dashboard.create_correlation_heatmap(corr_matrix)
                        st.plotly_chart(fig, use_container_width=True)

                elif analysis_type == "Cointegration Test":
                    st.subheader("Cointegration Analysis")

                    asset2 = st.sidebar.selectbox("Compare with", ["MSFT", "GOOGL", "AMZN", "SPY"], index=3)

                    asset1_data = collector.get_stock_data_yahoo(ticker, start_date, end_date)
                    asset1_data = preprocessor.clean_stock_data(asset1_data)

                    asset2_data = collector.get_stock_data_yahoo(asset2, start_date, end_date)
                    asset2_data = preprocessor.clean_stock_data(asset2_data)

                    coint_result = dashboard.analytics.perform_cointegration_test(asset1_data, asset2_data)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Test Statistic", f"{coint_result['test_statistic']:.4f}")
                        st.metric("P-Value", f"{coint_result['p_value']:.4f}")
                    with col2:
                        st.metric("Cointegrated", "Yes" if coint_result['is_cointegrated'] else "No")
                        st.metric("Confidence", coint_result['confidence_level'])

                elif analysis_type == "Beta Analysis":
                    st.subheader(f"Beta Analysis - {ticker} vs SPY")

                    benchmark_data = collector.get_stock_data_yahoo("SPY", start_date, end_date)
                    benchmark_data = preprocessor.clean_stock_data(benchmark_data)

                    beta = dashboard.analytics.calculate_beta(processed_data, benchmark_data)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=beta.index, y=beta,
                        mode='lines', name='Beta',
                        line=dict(color='blue', width=2)
                    ))
                    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Market Beta")
                    fig.update_layout(
                        title=f'Beta vs S&P 500 - {ticker}',
                        xaxis_title='Date',
                        yaxis_title='Beta',
                        height=500
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    current_beta = beta.dropna().iloc[-1] if not beta.dropna().empty else None
                    if current_beta:
                        st.metric("Current Beta", f"{current_beta:.3f}")

                elif analysis_type == "Risk Parity":
                    st.subheader("Risk Parity Portfolio")

                    # Sample portfolio weights (would be optimized in practice)
                    assets = ["AAPL", "MSFT", "GOOGL", "AMZN"]
                    weights = {asset: 1/len(assets) for asset in assets}

                    assets_data = {}
                    for asset in assets:
                        asset_data = collector.get_stock_data_yahoo(asset, start_date, end_date)
                        asset_data = preprocessor.clean_stock_data(asset_data)
                        assets_data[asset] = asset_data

                    fig = dashboard.create_risk_parity_visualization(assets_data, weights)
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
                logger.error(f"Dashboard analysis error: {e}", exc_info=True)

    # Custom indicator builder
    st.sidebar.header("Custom Indicator Builder")
    if st.sidebar.button("Open Indicator Builder"):
        st.subheader("Custom Indicator Builder")
        st.info("Feature coming soon - build your own technical indicators!")


if __name__ == "__main__":
    create_advanced_dashboard()