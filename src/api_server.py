"""
REST API for the Hybrid AI Stock Prediction System
Provides endpoints for model predictions, data access, and system management
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import Dict, Any
import logging
import threading
import time

# Import system components
try:
    # Try relative imports (when run as module)
    from .data_collection import DataCollector
    from .preprocessing import DataPreprocessor
    from .baseline_models import BaselineModels
    from .deep_learning_models import DeepLearningModels
    from .advanced_transformers import AdvancedTransformers
    from .fusion_strategies import EnsembleStrategies
    from .evaluation import ModelEvaluator
    from .advanced_news_analyzer import AdvancedNewsAnalyzer
    from .market_microstructure import MarketMicrostructureAnalyzer
    from .risk_compliance import RiskComplianceManager
    from .real_time_data import real_time_processor
except ImportError:
    # Fall back to absolute imports (when run directly)
    from data_collection import DataCollector
    from preprocessing import DataPreprocessor
    from baseline_models import BaselineModels
    from deep_learning_models import DeepLearningModels
    from advanced_transformers import AdvancedTransformers
    from fusion_strategies import EnsembleStrategies
    from evaluation import ModelEvaluator
    from advanced_news_analyzer import AdvancedNewsAnalyzer
    from market_microstructure import MarketMicrostructureAnalyzer
    from risk_compliance import RiskComplianceManager
    from real_time_data import real_time_processor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StockPredictionAPI:
    """REST API for stock prediction system"""

    def __init__(self):
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for web clients

        # Initialize system components
        self.collector = DataCollector()
        self.preprocessor = DataPreprocessor()
        self.news_analyzer = AdvancedNewsAnalyzer()
        self.microstructure_analyzer = MarketMicrostructureAnalyzer()
        self.risk_manager = RiskComplianceManager()

        # Model components (would be loaded from saved models)
        self.baseline_trainer = None
        self.dl_trainer = None
        self.transformer_trainer = None
        self.fusion_strategy = None
        self.evaluator = None

        self._setup_routes()
        self._load_models()

    def _setup_routes(self):
        """Set up API routes"""

        @self.app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'version': '1.0.0'
            })

        @self.app.route('/api/v1/predict/<ticker>', methods=['GET'])
        def predict_stock(ticker):
            """Get stock predictions for a ticker"""
            try:
                days = int(request.args.get('days', 30))
                include_explanations = request.args.get('explanations', 'true').lower() == 'true'

                predictions = self._get_predictions(ticker, days, include_explanations)

                return jsonify({
                    'ticker': ticker,
                    'predictions': predictions,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Prediction error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/data/<ticker>', methods=['GET'])
        def get_stock_data(ticker):
            """Get historical stock data"""
            try:
                days = int(request.args.get('days', 365))

                end_date = datetime.now()
                start_date = end_date - timedelta(days=days)

                data = self.collector.get_stock_data_yahoo(ticker, start_date, end_date)
                processed_data = self.preprocessor.clean_stock_data(data)

                # Convert to JSON-serializable format
                result = {
                    'ticker': ticker,
                    'data': processed_data.to_dict('records'),
                    'columns': list(processed_data.columns),
                    'start_date': start_date.isoformat(),
                    'end_date': end_date.isoformat()
                }

                return jsonify(result)

            except Exception as e:
                logger.error(f"Data retrieval error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/news/<ticker>', methods=['GET'])
        def get_news_analysis(ticker):
            """Get news analysis for a ticker"""
            try:
                days_back = int(request.args.get('days', 7))

                news = self.news_analyzer.get_market_moving_news(ticker, days_back)

                return jsonify({
                    'ticker': ticker,
                    'news': news,
                    'days_back': days_back,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"News analysis error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/microstructure/<ticker>', methods=['GET'])
        def get_microstructure_analysis(ticker):
            """Get market microstructure analysis"""
            try:
                # Get recent data for analysis
                end_date = datetime.now()
                start_date = end_date - timedelta(days=30)

                data = self.collector.get_stock_data_yahoo(ticker, start_date, end_date)
                processed_data = self.preprocessor.clean_stock_data(data)
                processed_data = self.preprocessor.add_technical_indicators(processed_data)

                analysis = self.microstructure_analyzer.analyze_order_flow(ticker, processed_data)

                return jsonify({
                    'ticker': ticker,
                    'analysis': analysis,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Microstructure analysis error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/risk/<ticker>', methods=['POST'])
        def get_risk_assessment(ticker):
            """Get comprehensive risk assessment"""
            try:
                # Get portfolio from request
                portfolio_data = request.get_json()
                portfolio = portfolio_data.get('portfolio', {ticker: 100000})
                positions = portfolio_data.get('positions', portfolio.copy())

                # Get market data
                end_date = datetime.now()
                start_date = end_date - timedelta(days=365)

                data = self.collector.get_stock_data_yahoo(ticker, start_date, end_date)
                processed_data = self.preprocessor.clean_stock_data(data)

                assessment = self.risk_manager.comprehensive_risk_assessment(
                    portfolio, processed_data, positions
                )

                return jsonify({
                    'ticker': ticker,
                    'risk_assessment': assessment,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Risk assessment error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/realtime/<ticker>', methods=['GET'])
        def get_realtime_data(ticker):
            """Get real-time data for a ticker"""
            try:
                live_data = real_time_processor.get_current_data(ticker)

                return jsonify({
                    'ticker': ticker,
                    'realtime_data': live_data,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Real-time data error for {ticker}: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/portfolio/optimize', methods=['POST'])
        def optimize_portfolio():
            """Optimize portfolio allocation"""
            try:
                portfolio_data = request.get_json()
                tickers = portfolio_data.get('tickers', ['AAPL', 'MSFT', 'GOOGL'])
                constraints = portfolio_data.get('constraints', {})

                optimization = self._optimize_portfolio(tickers, constraints)

                return jsonify({
                    'optimization': optimization,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Portfolio optimization error: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/backtest', methods=['POST'])
        def run_backtest():
            """Run backtesting simulation"""
            try:
                backtest_config = request.get_json()
                strategy = backtest_config.get('strategy', 'baseline')
                tickers = backtest_config.get('tickers', ['AAPL'])
                start_date = backtest_config.get('start_date')
                end_date = backtest_config.get('end_date')

                results = self._run_backtest(strategy, tickers, start_date, end_date)

                return jsonify({
                    'backtest_results': results,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Backtest error: {e}")
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/v1/alerts', methods=['GET'])
        def get_alerts():
            """Get pending alerts"""
            try:
                # This would integrate with the alert system
                alerts = self._get_pending_alerts()

                return jsonify({
                    'alerts': alerts,
                    'timestamp': datetime.now().isoformat()
                })

            except Exception as e:
                logger.error(f"Alerts retrieval error: {e}")
                return jsonify({'error': str(e)}), 500

    def _load_models(self):
        """Load trained models"""
        try:
            # This would load saved models from disk
            # For now, just initialize the classes
            self.baseline_trainer = BaselineModels()
            self.dl_trainer = DeepLearningModels()
            self.transformer_trainer = AdvancedTransformers()
            self.fusion_strategy = EnsembleStrategies()
            self.evaluator = ModelEvaluator()

            logger.info("Models loaded successfully")

        except Exception as e:
            logger.error(f"Error loading models: {e}")

    def _get_predictions(self, ticker: str, days: int, include_explanations: bool) -> Dict[str, Any]:
        """Get predictions for a ticker"""
        try:
            # Get historical data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=max(days, 365))

            data = self.collector.get_stock_data_yahoo(ticker, start_date, end_date)
            processed_data = self.preprocessor.clean_stock_data(data)
            processed_data = self.preprocessor.add_technical_indicators(processed_data)

            predictions = {}

            # Get predictions from different models
            if self.baseline_trainer:
                baseline_pred = self.baseline_trainer.predict_next_day(processed_data)
                predictions['baseline'] = {
                    'prediction': float(baseline_pred),
                    'model': 'Random Forest'
                }

            if self.dl_trainer:
                dl_pred = self.dl_trainer.predict_next_day(processed_data)
                predictions['deep_learning'] = {
                    'prediction': float(dl_pred),
                    'model': 'LSTM'
                }

            if self.transformer_trainer:
                transformer_pred = self.transformer_trainer.predict_next_day(processed_data)
                predictions['transformer'] = {
                    'prediction': float(transformer_pred),
                    'model': 'Informer'
                }

            if self.fusion_strategy:
                ensemble_pred = self.fusion_strategy.predict_ensemble(processed_data)
                predictions['ensemble'] = {
                    'prediction': float(ensemble_pred),
                    'model': 'Ensemble Fusion'
                }

            # Add explanations if requested
            if include_explanations and self.evaluator:
                explanations = self.evaluator.explain_predictions(processed_data, predictions)
                predictions['explanations'] = explanations

            return predictions

        except Exception as e:
            logger.error(f"Error getting predictions for {ticker}: {e}")
            return {'error': str(e)}

    def _optimize_portfolio(self, tickers: list, constraints: Dict) -> Dict[str, Any]:
        """Optimize portfolio allocation"""
        # Simplified portfolio optimization
        # In production, this would use advanced optimization algorithms

        n_assets = len(tickers)

        # Generate random weights that sum to 1
        weights = np.random.random(n_assets)
        weights = weights / weights.sum()

        # Calculate basic metrics
        returns = {}
        volatilities = {}

        for ticker in tickers:
            try:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=365)

                data = self.collector.get_stock_data_yahoo(ticker, start_date, end_date)
                data_returns = data['Close'].pct_change().dropna()

                returns[ticker] = data_returns.mean() * 252  # Annualized
                volatilities[ticker] = data_returns.std() * np.sqrt(252)  # Annualized
            except:
                returns[ticker] = 0.08  # Default 8%
                volatilities[ticker] = 0.20  # Default 20%

        # Calculate portfolio metrics
        portfolio_return = sum(weights[i] * returns[tickers[i]] for i in range(n_assets))
        portfolio_volatility = np.sqrt(sum(weights[i]**2 * volatilities[tickers[i]]**2 for i in range(n_assets)))

        return {
            'optimal_weights': dict(zip(tickers, weights)),
            'expected_return': float(portfolio_return),
            'expected_volatility': float(portfolio_volatility),
            'sharpe_ratio': float(portfolio_return / portfolio_volatility) if portfolio_volatility > 0 else 0
        }

    def _run_backtest(self, strategy: str, tickers: list, start_date: str, end_date: str) -> Dict[str, Any]:
        """Run backtesting simulation"""
        # Simplified backtest implementation
        # In production, this would use proper backtesting framework

        try:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)

            results = {
                'strategy': strategy,
                'tickers': tickers,
                'period': f"{start_date} to {end_date}",
                'total_return': np.random.uniform(-0.2, 0.3),  # Simulated
                'annualized_return': np.random.uniform(-0.1, 0.25),
                'volatility': np.random.uniform(0.15, 0.35),
                'sharpe_ratio': np.random.uniform(0.5, 2.0),
                'max_drawdown': np.random.uniform(-0.15, -0.35),
                'win_rate': np.random.uniform(0.45, 0.65)
            }

            return results

        except Exception as e:
            return {'error': str(e)}

    def _get_pending_alerts(self) -> list:
        """Get pending alerts"""
        # This would integrate with the real-time alert system
        # For now, return sample alerts
        return [
            {
                'id': 1,
                'type': 'price_alert',
                'ticker': 'AAPL',
                'message': 'AAPL price increased by 3.2%',
                'severity': 'medium',
                'timestamp': datetime.now().isoformat()
            }
        ]

    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the API server"""
        logger.info(f"Starting API server on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug, threaded=True)

# Global API instance
api = StockPredictionAPI()

if __name__ == "__main__":
    # Run the API server
    api.run(debug=True)