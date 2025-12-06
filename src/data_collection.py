"""
Data collection module for stock prices, news, and social media data.
"""

import yfinance as yf
import pandas as pd
from alpha_vantage.timeseries import TimeSeries
from newsapi import NewsApiClient
import tweepy
import requests
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

class DataCollector:
    def __init__(self):
        self.alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        self.news_api_key = os.getenv('NEWS_API_KEY')
        self.twitter_bearer_token = os.getenv('TWITTER_BEARER_TOKEN')
        self.world_bank_base_url = "http://api.worldbank.org/v2"
        self.imf_base_url = "http://dataservices.imf.org/REST/SDMX_JSON.svc"

    def get_stock_data_yahoo(self, ticker, start_date, end_date):
        """Fetch stock data from Yahoo Finance."""
        data = yf.download(ticker, start=start_date, end=end_date)
        return data

    def get_stock_data_alpha_vantage(self, ticker):
        """Fetch stock data from Alpha Vantage."""
        if not self.alpha_vantage_key:
            raise ValueError("Alpha Vantage API key not found")
        ts = TimeSeries(key=self.alpha_vantage_key, output_format='pandas')
        data, meta_data = ts.get_daily(symbol=ticker, outputsize='full')
        return data

    def get_economic_data_world_bank(self, country_code="USA", indicator="NY.GDP.MKTP.CD", start_year=2010, end_year=2023):
        """Fetch economic data from World Bank API."""
        url = f"{self.world_bank_base_url}/country/{country_code}/indicator/{indicator}"
        params = {
            "format": "json",
            "date": f"{start_year}:{end_year}",
            "per_page": 1000
        }
        response = requests.get(url, params=params)
        data = response.json()
        
        if len(data) > 1 and data[1]:
            df = pd.DataFrame(data[1])
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            df = df.set_index('date').sort_index()
            return df[['value']].rename(columns={'value': indicator})
        return pd.DataFrame()

    def get_economic_data_imf(self, country_code="US", indicator="NGDP_R", start_year=2010, end_year=2023):
        """Fetch economic data from IMF API."""
        url = f"{self.imf_base_url}/CompactData/IFS/M.{country_code}.{indicator}"
        response = requests.get(url)
        data = response.json()
        
        if 'CompactData' in data and 'DataSet' in data['CompactData']:
            series_data = data['CompactData']['DataSet']['Series']
            if 'Obs' in series_data:
                records = []
                for obs in series_data['Obs']:
                    records.append({
                        'date': obs['@TIME_PERIOD'],
                        'value': float(obs['@OBS_VALUE']) if '@OBS_VALUE' in obs else None
                    })
                df = pd.DataFrame(records)
                df['date'] = pd.to_datetime(df['date'])
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
                df = df.set_index('date').sort_index()
                return df[['value']].rename(columns={'value': indicator})
        return pd.DataFrame()

    def get_central_bank_data_sri_lanka(self, start_date, end_date):
        """Fetch economic data from Central Bank of Sri Lanka."""
        # This would require scraping or API access to CBSL website
        # For now, return placeholder
        dates = pd.date_range(start=start_date, end=end_date, freq='M')
        # Placeholder data - in real implementation, scrape from CBSL
        data = {
            'interest_rate': [4.5 + 0.1 * i for i in range(len(dates))],
            'inflation': [2.0 + 0.05 * i for i in range(len(dates))]
        }
        df = pd.DataFrame(data, index=dates)
        return df

    def get_news_data(self, query, from_date, to_date):
        """Fetch news articles."""
        if not self.news_api_key:
            raise ValueError("News API key not found")
        newsapi = NewsApiClient(api_key=self.news_api_key)
        articles = newsapi.get_everything(q=query,
                                        from_param=from_date,
                                        to=to_date,
                                        language='en',
                                        sort_by='relevancy')
        return articles['articles']

    def get_twitter_data(self, query, count=100):
        """Fetch tweets (requires Twitter API v2)."""
        if not self.twitter_bearer_token:
            raise ValueError("Twitter Bearer Token not found")
        client = tweepy.Client(bearer_token=self.twitter_bearer_token)
        tweets = client.search_recent_tweets(query=query, max_results=count)
        return tweets.data if tweets.data else []

    def get_stock_data_yahoo(self, ticker, start_date, end_date):
        """Fetch stock data from Yahoo Finance."""
        data = yf.download(ticker, start=start_date, end=end_date)
        return data

    def get_stock_data_alpha_vantage(self, ticker):
        """Fetch stock data from Alpha Vantage."""
        if not self.alpha_vantage_key:
            raise ValueError("Alpha Vantage API key not found")
        ts = TimeSeries(key=self.alpha_vantage_key, output_format='pandas')
        data, meta_data = ts.get_daily(symbol=ticker, outputsize='full')
        return data

    def get_news_data(self, query, from_date, to_date):
        """Fetch news articles."""
        if not self.news_api_key:
            raise ValueError("News API key not found")
        newsapi = NewsApiClient(api_key=self.news_api_key)
        articles = newsapi.get_everything(q=query,
                                        from_param=from_date,
                                        to=to_date,
                                        language='en',
                                        sort_by='relevancy')
        return articles['articles']

    def get_twitter_data(self, query, count=100):
        """Fetch tweets (requires Twitter API v2)."""
        if not self.twitter_bearer_token:
            raise ValueError("Twitter Bearer Token not found")
        client = tweepy.Client(bearer_token=self.twitter_bearer_token)
        tweets = client.search_recent_tweets(query=query, max_results=count)
        return tweets.data if tweets.data else []

# Example usage
if __name__ == "__main__":
    collector = DataCollector()
    # Get AAPL data for last 30 days
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    data = collector.get_stock_data_yahoo('AAPL', start_date, end_date)
    print(data.head())