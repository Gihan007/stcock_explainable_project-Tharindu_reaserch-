"""
Enhanced Backtesting Engine for Trading Strategies
Provides comprehensive backtesting with transaction costs, slippage, and performance analytics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Callable
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BacktestResult:
    """Container for backtest results"""

    def __init__(self):
        self.portfolio_values = []
        self.returns = []
        self.trades = []
        self.dates = []
        self.metrics = {}

    def add_data_point(self, date: datetime, portfolio_value: float, returns: float):
        """Add a data point to the backtest"""
        self.dates.append(date)
        self.portfolio_values.append(portfolio_value)
        self.returns.append(returns)

    def add_trade(self, trade: Dict):
        """Add a trade to the backtest"""
        self.trades.append(trade)

    def calculate_metrics(self):
        """Calculate comprehensive performance metrics"""
        if not self.portfolio_values:
            return {}

        # Basic metrics
        total_return = (self.portfolio_values[-1] / self.portfolio_values[0]) - 1
        annualized_return = total_return * (252 / len(self.returns)) if self.returns else 0

        # Volatility and Sharpe ratio
        returns_series = pd.Series(self.returns)
        volatility = returns_series.std() * np.sqrt(252)
        sharpe_ratio = (annualized_return / volatility) if volatility > 0 else 0

        # Maximum drawdown
        cumulative = np.cumprod(1 + np.array(self.returns))
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max
        max_drawdown = drawdowns.min()

        # Win rate and profit factor
        winning_trades = [t for t in self.trades if t.get('pnl', 0) > 0]
        losing_trades = [t for t in self.trades if t.get('pnl', 0) < 0]

        win_rate = len(winning_trades) / len(self.trades) if self.trades else 0

        total_wins = sum(t.get('pnl', 0) for t in winning_trades)
        total_losses = abs(sum(t.get('pnl', 0) for t in losing_trades))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')

        # Risk-adjusted metrics
        sortino_ratio = self._calculate_sortino_ratio(returns_series)
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # Trade metrics
        avg_trade = np.mean([t.get('pnl', 0) for t in self.trades]) if self.trades else 0
        avg_win = np.mean([t.get('pnl', 0) for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.get('pnl', 0) for t in losing_trades]) if losing_trades else 0

        self.metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trades),
            'avg_trade': avg_trade,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'largest_win': max([t.get('pnl', 0) for t in winning_trades]) if winning_trades else 0,
            'largest_loss': min([t.get('pnl', 0) for t in losing_trades]) if losing_trades else 0
        }

        return self.metrics

    def _calculate_sortino_ratio(self, returns: pd.Series) -> float:
        """Calculate Sortino ratio"""
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return 0

        downside_std = downside_returns.std()
        if downside_std == 0:
            return 0

        expected_return = returns.mean()
        sortino = expected_return / downside_std * np.sqrt(252)
        return sortino

    def plot_results(self):
        """Generate performance plots"""
        if not self.portfolio_values:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Portfolio value over time
        axes[0, 0].plot(self.dates, self.portfolio_values)
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Drawdown chart
        cumulative = np.cumprod(1 + np.array(self.returns))
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max

        axes[0, 1].fill_between(self.dates, drawdowns, 0, color='red', alpha=0.3)
        axes[0, 1].set_title('Drawdown Over Time')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Monthly returns histogram
        if len(self.returns) > 21:  # At least a month of data
            monthly_returns = pd.Series(self.returns).rolling(21).sum()
            axes[1, 0].hist(monthly_returns, bins=20, alpha=0.7)
            axes[1, 0].set_title('Monthly Returns Distribution')
            axes[1, 0].set_xlabel('Monthly Return')
            axes[1, 0].set_ylabel('Frequency')

        # Rolling Sharpe ratio
        if len(self.returns) > 63:  # At least 3 months
            rolling_sharpe = pd.Series(self.returns).rolling(63).apply(
                lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() > 0 else 0
            )
            axes[1, 1].plot(self.dates[63:], rolling_sharpe[63:])
            axes[1, 1].set_title('Rolling Sharpe Ratio (3-Month)')
            axes[1, 1].set_ylabel('Sharpe Ratio')
            axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return fig


class TransactionCosts:
    """Handle transaction cost calculations"""

    def __init__(self, commission_per_share: float = 0.005,
                 commission_per_trade: float = 1.0,
                 spread_cost: float = 0.0005,
                 market_impact: float = 0.001):
        self.commission_per_share = commission_per_share
        self.commission_per_trade = commission_per_trade
        self.spread_cost = spread_cost
        self.market_impact = market_impact

    def calculate_trade_cost(self, shares: float, price: float, is_buy: bool = True) -> float:
        """Calculate total cost for a trade"""
        trade_value = shares * price

        # Commission costs
        commission_cost = (shares * self.commission_per_share) + self.commission_per_trade

        # Spread costs (simplified)
        spread_cost = trade_value * self.spread_cost

        # Market impact (increases with trade size)
        impact_cost = trade_value * self.market_impact * (trade_value / 1000000)  # Scale with size

        total_cost = commission_cost + spread_cost + impact_cost

        return total_cost


class EnhancedBacktester:
    """Enhanced backtesting engine with realistic trading conditions"""

    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.transaction_costs = TransactionCosts()
        self.slippage_model = 'fixed'  # 'fixed', 'volume_based', or 'adaptive'

    def run_backtest(self, strategy: Callable, data: pd.DataFrame,
                    start_date: datetime = None, end_date: datetime = None,
                    **strategy_params) -> BacktestResult:
        """
        Run a comprehensive backtest

        Args:
            strategy: Strategy function that takes (data, current_position, cash) and returns (action, size)
            data: Historical price data with OHLCV
            start_date/end_date: Backtest period
            strategy_params: Additional parameters for the strategy
        """

        # Prepare data
        backtest_data = self._prepare_data(data, start_date, end_date)

        if backtest_data.empty:
            raise ValueError("No data available for backtest period")

        # Initialize backtest state
        result = BacktestResult()
        cash = self.initial_capital
        position = 0  # Shares held
        portfolio_value = cash

        # Track entry price for position
        entry_price = 0

        # Iterate through each trading day
        for idx, row in backtest_data.iterrows():
            current_price = row['Close']
            high_price = row['High']
            low_price = row['Low']
            volume = row['Volume']

            # Get strategy signal
            signal_data = {
                'price': current_price,
                'high': high_price,
                'low': low_price,
                'volume': volume,
                'position': position,
                'cash': cash,
                'portfolio_value': portfolio_value
            }

            # Add technical indicators if available
            for col in backtest_data.columns:
                if col not in ['Open', 'High', 'Low', 'Close', 'Volume']:
                    signal_data[col] = row[col]

            action, target_shares = strategy(signal_data, **strategy_params)

            # Execute trade if needed
            shares_to_trade = target_shares - position

            if abs(shares_to_trade) > 0:
                # Calculate execution price with slippage
                execution_price = self._calculate_execution_price(
                    current_price, high_price, low_price, shares_to_trade, volume
                )

                # Calculate transaction costs
                trade_cost = self.transaction_costs.calculate_trade_cost(
                    abs(shares_to_trade), execution_price, shares_to_trade > 0
                )

                # Execute trade
                trade_value = abs(shares_to_trade) * execution_price

                if shares_to_trade > 0:  # Buy
                    total_cost = trade_value + trade_cost
                    if total_cost <= cash:
                        cash -= total_cost
                        position += shares_to_trade
                        entry_price = (entry_price * (position - shares_to_trade) + execution_price * shares_to_trade) / position
                    else:
                        # Partial fill or skip
                        continue
                else:  # Sell
                    cash += (trade_value - trade_cost)
                    position += shares_to_trade  # shares_to_trade is negative

                # Record trade
                trade_record = {
                    'date': idx,
                    'action': 'BUY' if shares_to_trade > 0 else 'SELL',
                    'shares': abs(shares_to_trade),
                    'price': execution_price,
                    'cost': trade_cost,
                    'position_after': position,
                    'cash_after': cash
                }

                # Calculate P&L for closed positions
                if action == 'SELL' and position == 0:
                    trade_record['pnl'] = (execution_price - entry_price) * abs(shares_to_trade) - trade_cost
                    entry_price = 0

                result.add_trade(trade_record)

            # Update portfolio value
            current_portfolio_value = cash + (position * current_price)
            daily_return = (current_portfolio_value / portfolio_value) - 1 if portfolio_value > 0 else 0

            result.add_data_point(idx, current_portfolio_value, daily_return)
            portfolio_value = current_portfolio_value

        # Calculate final metrics
        result.calculate_metrics()

        return result

    def _prepare_data(self, data: pd.DataFrame, start_date: datetime = None,
                     end_date: datetime = None) -> pd.DataFrame:
        """Prepare data for backtesting"""
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            raise ValueError(f"Data must contain columns: {required_cols}")

        # Filter date range
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]

        # Sort by date
        data = data.sort_index()

        return data

    def _calculate_execution_price(self, current_price: float, high: float, low: float,
                                 shares: float, volume: float) -> float:
        """Calculate execution price with slippage"""
        if self.slippage_model == 'fixed':
            # Fixed slippage of 0.1%
            slippage = 0.001
            if shares > 0:  # Buy - pay higher price
                return current_price * (1 + slippage)
            else:  # Sell - receive lower price
                return current_price * (1 - slippage)

        elif self.slippage_model == 'volume_based':
            # Slippage based on trade size relative to volume
            trade_ratio = abs(shares) / volume if volume > 0 else 0
            slippage = min(trade_ratio * 0.01, 0.05)  # Max 5% slippage

            if shares > 0:
                return current_price * (1 + slippage)
            else:
                return current_price * (1 - slippage)

        else:
            # No slippage
            return current_price

    def compare_strategies(self, strategies: Dict[str, Callable], data: pd.DataFrame,
                          **strategy_params) -> Dict[str, BacktestResult]:
        """Compare multiple strategies"""
        results = {}

        for strategy_name, strategy_func in strategies.items():
            logger.info(f"Running backtest for strategy: {strategy_name}")
            result = self.run_backtest(strategy_func, data, **strategy_params)
            results[strategy_name] = result

        return results

    def walk_forward_analysis(self, strategy: Callable, data: pd.DataFrame,
                            train_window: int = 252, test_window: int = 21,
                            step_size: int = 21) -> List[BacktestResult]:
        """Perform walk-forward analysis"""
        results = []

        # Ensure we have enough data
        if len(data) < train_window + test_window:
            raise ValueError("Not enough data for walk-forward analysis")

        # Perform rolling window analysis
        for i in range(0, len(data) - train_window - test_window + 1, step_size):
            train_end = i + train_window
            test_end = train_end + test_window

            train_data = data.iloc[i:train_end]
            test_data = data.iloc[train_end:test_end]

            # In practice, you would train the model on train_data
            # For now, just run backtest on test data
            result = self.run_backtest(strategy, test_data)
            results.append(result)

        return results


# Example trading strategies
def moving_average_crossover_strategy(signal_data: Dict, fast_period: int = 20,
                                   slow_period: int = 50) -> Tuple[str, float]:
    """Moving average crossover strategy"""
    # This is a simplified example - in practice you'd calculate MAs from historical data
    fast_ma = signal_data.get(f'SMA_{fast_period}', signal_data['price'])
    slow_ma = signal_data.get(f'SMA_{slow_period}', signal_data['price'])

    current_position = signal_data['position']
    cash = signal_data['cash']
    price = signal_data['price']

    if fast_ma > slow_ma and current_position == 0:
        # Buy signal
        shares_to_buy = min(cash // price, 100)  # Buy up to 100 shares
        return 'BUY', shares_to_buy
    elif fast_ma < slow_ma and current_position > 0:
        # Sell signal
        return 'SELL', 0

    return 'HOLD', current_position


def mean_reversion_strategy(signal_data: Dict, lookback: int = 20,
                           entry_threshold: float = 2.0) -> Tuple[str, float]:
    """Mean reversion strategy"""
    # Simplified - would use actual price history
    current_price = signal_data['price']
    sma = signal_data.get(f'SMA_{lookback}', current_price)
    std = signal_data.get('rolling_std', current_price * 0.05)

    z_score = (current_price - sma) / std if std > 0 else 0

    current_position = signal_data['position']
    cash = signal_data['cash']
    price = signal_data['price']

    if z_score < -entry_threshold and current_position == 0:
        # Price is significantly below mean - buy
        shares_to_buy = min(cash // price, 100)
        return 'BUY', shares_to_buy
    elif z_score > entry_threshold and current_position > 0:
        # Price is significantly above mean - sell
        return 'SELL', 0

    return 'HOLD', current_position


if __name__ == "__main__":
    # Example usage
    from src.data_collection import DataCollector
    from src.preprocessing import DataPreprocessor

    # Get some sample data
    collector = DataCollector()
    preprocessor = DataPreprocessor()

    data = collector.get_stock_data_yahoo('AAPL', datetime.now() - timedelta(days=365), datetime.now())
    processed_data = preprocessor.clean_stock_data(data)
    processed_data = preprocessor.add_technical_indicators(processed_data)

    # Run backtest
    backtester = EnhancedBacktester(initial_capital=100000)

    # Test moving average strategy
    result = backtester.run_backtest(moving_average_crossover_strategy, processed_data)

    print("Backtest Results:")
    print(f"Total Return: {result.metrics['total_return']:.2%}")
    print(f"Sharpe Ratio: {result.metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {result.metrics['max_drawdown']:.2%}")
    print(f"Win Rate: {result.metrics['win_rate']:.2%}")
    print(f"Total Trades: {result.metrics['total_trades']}")