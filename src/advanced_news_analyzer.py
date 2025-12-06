"""
Advanced News Sentiment Analysis Module
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from transformers import pipeline
import yfinance as yf
from textblob import TextBlob
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class AdvancedNewsAnalyzer:
    def __init__(self, news_api_key=None, alpha_vantage_key=None):
        self.news_api_key = news_api_key
        self.alpha_vantage_key = alpha_vantage_key

        # Try to initialize BERT sentiment analyzer, fallback to TextBlob if it fails
        try:
            self.sentiment_analyzer = pipeline("sentiment-analysis",
                                             model="nlptown/bert-base-multilingual-uncased-sentiment")
            self.use_bert = True
        except Exception as e:
            print(f"Warning: Could not load BERT model ({e}), falling back to TextBlob")
            self.sentiment_analyzer = None
            self.use_bert = False

    def get_market_moving_news(self, ticker, days_back=7):
        """Fetch news that could significantly impact stock prices."""
        # Keywords that indicate market-moving news
        market_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'guidance', 'forecast',
            'merger', 'acquisition', 'lawsuit', 'regulation', 'FDA', 'clinical trial',
            'bankruptcy', 'dividend', 'split', 'buyback', 'CEO', 'management',
            'supply chain', 'tariff', 'trade war', 'recession', 'inflation'
        ]

        # Get news from multiple sources
        news_data = self._fetch_comprehensive_news(ticker, days_back)

        # Analyze sentiment and impact
        analyzed_news = []
        for article in news_data:
            impact_score = self._calculate_news_impact(article, market_keywords)
            if impact_score > 0.3:  # Only high-impact news
                sentiment = self._analyze_sentiment(article['title'] + ' ' + article.get('description', ''))
                analyzed_news.append({
                    'title': article['title'],
                    'source': article.get('source', {}).get('name', 'Unknown'),
                    'published_at': article['publishedAt'],
                    'url': article['url'],
                    'sentiment': sentiment,
                    'impact_score': impact_score,
                    'reason': self._explain_impact_reason(article, sentiment, impact_score)
                })

        return sorted(analyzed_news, key=lambda x: x['impact_score'], reverse=True)

    def _calculate_news_impact(self, article, keywords):
        """Calculate how impactful this news might be."""
        title = article.get('title', '').lower()
        description = article.get('description', '').lower()

        # Keyword matching
        keyword_score = 0
        for keyword in keywords:
            if keyword in title or keyword in description:
                keyword_score += 1

        # Source credibility (major financial news sources get higher scores)
        credible_sources = ['Bloomberg', 'Reuters', 'WSJ', 'Financial Times', 'CNBC', 'Yahoo Finance']
        source_score = 1.5 if article.get('source', {}).get('name', '') in credible_sources else 1.0

        # Recency factor (newer news has higher impact)
        published_time = pd.to_datetime(article.get('publishedAt', datetime.now()))
        hours_old = (datetime.now() - published_time.replace(tzinfo=None)).total_seconds() / 3600
        recency_score = max(0.1, 1 - (hours_old / 24))  # Decay over 24 hours

        # Length factor (detailed articles often more significant)
        content_length = len(title) + len(description)
        length_score = min(1.5, content_length / 200)  # Normalize

        impact_score = (keyword_score * 0.4 + source_score * 0.3 +
                       recency_score * 0.2 + length_score * 0.1)

        return min(impact_score, 5.0)  # Cap at 5.0

    def _analyze_sentiment(self, text):
        """Advanced sentiment analysis with fallback."""
        try:
            if self.use_bert and self.sentiment_analyzer:
                # Use BERT model for better accuracy
                result = self.sentiment_analyzer(text[:512])[0]  # Limit text length

                # Convert to numerical score
                label = result['label']
                confidence = result['score']

                if '5' in label or '4' in label:
                    score = confidence
                elif '3' in label:
                    score = 0.5
                else:
                    score = -confidence

                return score
            else:
                # Fallback to TextBlob
                return TextBlob(text).sentiment.polarity
        except Exception as e:
            print(f"Warning: Sentiment analysis failed ({e}), using TextBlob fallback")
            # Fallback to TextBlob
            return TextBlob(text).sentiment.polarity

    def _explain_impact_reason(self, article, sentiment, impact_score):
        """Explain why this news could impact the stock."""
        title = article.get('title', '').lower()
        reasons = []

        # Analyze keywords and provide explanations
        if 'earnings' in title:
            if sentiment > 0.5:
                reasons.append("Strong earnings beat could drive positive momentum")
            elif sentiment < -0.5:
                reasons.append("Earnings miss may trigger profit-taking")

        if 'merger' in title or 'acquisition' in title:
            reasons.append("M&A activity often causes significant price volatility")

        if 'lawsuit' in title:
            reasons.append("Legal proceedings can impact company valuation and operations")

        if 'regulation' in title or 'fda' in title:
            reasons.append("Regulatory changes can fundamentally alter business prospects")

        if 'ceo' in title or 'management' in title:
            reasons.append("Leadership changes often signal strategic shifts")

        if 'supply chain' in title:
            reasons.append("Supply disruptions can affect production and profitability")

        if not reasons:
            if sentiment > 0.3:
                reasons.append("Positive sentiment may attract buying interest")
            elif sentiment < -0.3:
                reasons.append("Negative sentiment could pressure stock prices")

        return "; ".join(reasons) if reasons else "General market sentiment impact"

    def get_sector_news_impact(self, sector_tickers):
        """Analyze news impact across a sector."""
        sector_news = {}
        for ticker in sector_tickers:
            news = self.get_market_moving_news(ticker, days_back=3)
            sector_news[ticker] = news

        # Calculate sector-wide sentiment
        sector_sentiment = {}
        for ticker, news_list in sector_news.items():
            if news_list:
                avg_sentiment = np.mean([n['sentiment'] for n in news_list])
                avg_impact = np.mean([n['impact_score'] for n in news_list])
                sector_sentiment[ticker] = {
                    'avg_sentiment': avg_sentiment,
                    'avg_impact': avg_impact,
                    'top_news': news_list[:3]  # Top 3 most impactful news
                }

        return sector_sentiment

    def _fetch_comprehensive_news(self, ticker, days_back):
        """Fetch news from multiple sources."""
        # This would integrate with multiple news APIs
        # For now, return sample structure
        return [
            {
                'title': f'{ticker} Reports Strong Q4 Earnings',
                'description': f'{ticker} exceeded analyst expectations with record revenue growth.',
                'source': {'name': 'Bloomberg'},
                'publishedAt': (datetime.now() - timedelta(hours=2)).isoformat(),
                'url': f'https://bloomberg.com/{ticker}-earnings'
            },
            {
                'title': f'{ticker} Faces New Regulatory Scrutiny',
                'description': f'Government investigation could impact {ticker} operations.',
                'source': {'name': 'Reuters'},
                'publishedAt': (datetime.now() - timedelta(hours=6)).isoformat(),
                'url': f'https://reuters.com/{ticker}-regulation'
            }
        ]