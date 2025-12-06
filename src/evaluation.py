"""
Evaluation module for model performance and backtesting.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    def __init__(self):
        pass

    def calculate_metrics(self, y_true, y_pred):
        """Calculate standard regression metrics."""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        return {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2
        }

    def explain_model_shap(self, model, X_train, X_test, feature_names=None, max_evals=1000):
        """Generate SHAP explanations for model predictions."""
        try:
            if hasattr(model, 'predict'):
                # For scikit-learn models
                explainer = shap.Explainer(model, X_train)
                shap_values = explainer(X_test)
            elif hasattr(model, 'predict_proba'):
                # For classification models (if applicable)
                explainer = shap.Explainer(model, X_train)
                shap_values = explainer(X_test)
            else:
                # For deep learning models
                explainer = shap.DeepExplainer(model, X_train[:100])  # Use subset for speed
                shap_values = explainer.shap_values(X_test[:100])

            return shap_values, explainer
        except Exception as e:
            print(f"SHAP explanation failed: {e}")
            return None, None

    def plot_shap_summary(self, shap_values, X_test, feature_names=None, save_path=None):
        """Plot SHAP summary plot."""
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()

    def plot_shap_waterfall(self, shap_values, X_test, feature_names=None, sample_idx=0, save_path=None):
        """Plot SHAP waterfall plot for a single prediction."""
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[sample_idx], feature_names=feature_names, show=False)
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()

    def attention_heatmap(self, attention_weights, feature_names=None, save_path=None):
        """Create heatmap for attention weights."""
        plt.figure(figsize=(12, 8))
        if feature_names:
            sns.heatmap(attention_weights, xticklabels=feature_names, yticklabels=feature_names,
                       cmap='viridis', annot=True, fmt='.2f')
        else:
            sns.heatmap(attention_weights, cmap='viridis', annot=True, fmt='.2f')
        plt.title('Attention Heatmap')
        plt.xlabel('Features')
        plt.ylabel('Features')
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()

    def backtest_portfolio(self, predictions, actual_prices, initial_capital=100000, transaction_cost=0.001):
        """Simple backtesting simulation."""
        capital = initial_capital
        position = 0  # Number of shares
        portfolio_values = []

        # Convert to numpy array if pandas
        if hasattr(actual_prices, 'values'):
            actual_prices = actual_prices.values
        if hasattr(predictions, 'values'):
            predictions = predictions.values

        for i in range(len(predictions)):
            if i == 0:
                # Initial investment
                shares_to_buy = int(capital // actual_prices[i])
                capital -= shares_to_buy * actual_prices[i] * (1 + transaction_cost)
                position = shares_to_buy
            else:
                # Rebalance based on prediction
                predicted_return = (predictions[i] - actual_prices[i-1]) / actual_prices[i-1]
                if predicted_return > 0.01:  # Buy signal
                    shares_to_buy = int(capital // actual_prices[i])
                    capital -= shares_to_buy * actual_prices[i] * (1 + transaction_cost)
                    position += shares_to_buy
                elif predicted_return < -0.01:  # Sell signal
                    capital += position * actual_prices[i] * (1 - transaction_cost)
                    position = 0

            portfolio_value = capital + position * actual_prices[i]
            portfolio_values.append(portfolio_value)

        # Calculate metrics
        final_value = portfolio_values[-1]
        total_return = (final_value - initial_capital) / initial_capital
        max_drawdown = self.calculate_max_drawdown(portfolio_values)
        sharpe_ratio = self.calculate_sharpe_ratio(portfolio_values)

        return {
            'Final Portfolio Value': final_value,
            'Total Return': total_return,
            'Max Drawdown': max_drawdown,
            'Sharpe Ratio': sharpe_ratio
        }

    def calculate_max_drawdown(self, portfolio_values):
        """Calculate maximum drawdown."""
        peak = portfolio_values[0]
        max_dd = 0
        for value in portfolio_values:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def calculate_sharpe_ratio(self, portfolio_values, risk_free_rate=0.02):
        """Calculate Sharpe ratio."""
        portfolio_values = np.array(portfolio_values).flatten()
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        if np.std(excess_returns) == 0:
            return 0
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        return sharpe

# Example usage
if __name__ == "__main__":
    evaluator = ModelEvaluator()
    # Sample data
    y_true = np.array([100, 105, 102, 108, 110])
    y_pred = np.array([101, 104, 103, 107, 109])
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    print(metrics)