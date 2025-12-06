"""
Streaming news module for real-time news feeds and sentiment analysis.
"""

import asyncio
import threading
import time
import requests
import os
from datetime import datetime, timedelta
from newsapi import NewsApiClient
from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import deque
from dotenv import load_dotenv

load_dotenv()

class StreamingNewsAnalyzer:
    def __init__(self, max_news_buffer=500, update_interval=300):  # 5 minutes
        self.news_api_key = os.getenv('NEWS_API_KEY')
        self.newsapi = NewsApiClient(api_key=self.news_api_key) if self.news_api_key else None
        self.max_news_buffer = max_news_buffer
        self.update_interval = update_interval
        self.news_buffers = {}  # query/symbol -> deque of news items
        self.news_listeners = []
        self.is_running = False
        self.sia = SentimentIntensityAnalyzer()
        
        # Download required NLTK data
        try:
            nltk.download('vader_lexicon', quiet=True)
        except:
            pass

    def add_news_listener(self, listener):
        """Add a listener for new news updates."""
        self.news_listeners.append(listener)

    def remove_news_listener(self, listener):
        """Remove a news listener."""
        if listener in self.news_listeners:
            self.news_listeners.remove(listener)

    def start_news_streaming(self, queries):
        """Start streaming news for given queries/symbols."""
        if self.is_running:
            return
        
        self.is_running = True
        
        # Initialize buffers for each query
        for query in queries:
            self.news_buffers[query] = deque(maxlen=self.max_news_buffer)
        
        # Start streaming thread
        streaming_thread = threading.Thread(target=self._news_streaming_loop, daemon=True)
        streaming_thread.start()

    def stop_news_streaming(self):
        """Stop news streaming."""
        self.is_running = False

    def _news_streaming_loop(self):
        """Main news streaming loop."""
        while self.is_running:
            try:
                for query in self.news_buffers.keys():
                    new_articles = self._fetch_latest_news(query)
                    
                    for article in new_articles:
                        # Check if article is new
                        if self._is_new_article(query, article):
                            processed_article = self._process_article(article)
                            self.news_buffers[query].append(processed_article)
                            
                            # Notify listeners
                            for listener in self.news_listeners:
                                listener(query, processed_article)
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                print(f"Error in news streaming: {e}")
                time.sleep(60)  # Wait longer on error

    def _fetch_latest_news(self, query):
        """Fetch latest news for a query."""
        if not self.newsapi:
            return []
        
        try:
            # Get news from last hour
            from_date = (datetime.now() - timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%S')
            
            articles = self.newsapi.get_everything(
                q=query,
                from_param=from_date,
                language='en',
                sort_by='publishedAt',
                page_size=10
            )
            
            return articles.get('articles', [])
            
        except Exception as e:
            print(f"Error fetching news for {query}: {e}")
            return []

    def _is_new_article(self, query, article):
        """Check if article is new (not in buffer)."""
        buffer = self.news_buffers[query]
        article_url = article.get('url')
        
        if not article_url:
            return True
        
        # Check if URL already exists in buffer
        for existing in buffer:
            if existing.get('url') == article_url:
                return False
        
        return True

    def _process_article(self, article):
        """Process and analyze a news article."""
        title = article.get('title', '')
        description = article.get('description', '')
        content = article.get('content', '')
        
        # Combine text for analysis
        full_text = f"{title} {description} {content}".strip()
        
        # Sentiment analysis
        vader_sentiment = self.sia.polarity_scores(full_text)
        textblob_sentiment = TextBlob(full_text).sentiment
        
        # Determine if market-moving
        market_impact_score = self._calculate_market_impact(
            title, description, vader_sentiment['compound']
        )
        
        processed = {
            'title': title,
            'description': description,
            'content': content,
            'url': article.get('url'),
            'source': article.get('source', {}).get('name'),
            'published_at': article.get('publishedAt'),
            'author': article.get('author'),
            'sentiment': {
                'vader_compound': vader_sentiment['compound'],
                'vader_pos': vader_sentiment['pos'],
                'vader_neg': vader_sentiment['neg'],
                'vader_neu': vader_sentiment['neu'],
                'textblob_polarity': textblob_sentiment.polarity,
                'textblob_subjectivity': textblob_sentiment.subjectivity
            },
            'market_impact_score': market_impact_score,
            'is_market_moving': market_impact_score > 3.0,
            'processed_at': datetime.now().isoformat(),
            'keywords': self._extract_keywords(full_text)
        }
        
        return processed

    def _calculate_market_impact(self, title, description, sentiment_score):
        """Calculate market impact score (0-5)."""
        impact_score = 0
        
        # Keywords that indicate market impact
        high_impact_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'merger', 'acquisition',
            'lawsuit', 'regulation', 'fed', 'federal reserve', 'interest rate',
            'recession', 'bankruptcy', 'dividend', 'split', 'guidance'
        ]
        
        low_impact_keywords = [
            'analysis', 'opinion', 'forecast', 'prediction', 'technical',
            'chart', 'pattern', 'indicator'
        ]
        
        text = f"{title} {description}".lower()
        
        # Check for high impact keywords
        high_impact_count = sum(1 for keyword in high_impact_keywords if keyword in text)
        low_impact_count = sum(1 for keyword in low_impact_keywords if keyword in text)
        
        # Base score from keywords
        impact_score += min(high_impact_count * 1.5, 3.0)
        impact_score -= min(low_impact_count * 0.5, 1.0)
        
        # Sentiment contribution
        sentiment_contribution = abs(sentiment_score) * 1.5
        impact_score += sentiment_contribution
        
        # Ensure score is between 0 and 5
        return max(0, min(5, impact_score))

    def _extract_keywords(self, text):
        """Extract key financial keywords from text."""
        # Simple keyword extraction (could be improved with NLP)
        financial_keywords = [
            'stock', 'market', 'price', 'trading', 'investor', 'earnings',
            'revenue', 'profit', 'loss', 'growth', 'decline', 'bull', 'bear',
            'volatility', 'momentum', 'resistance', 'support', 'breakout'
        ]
        
        text_lower = text.lower()
        found_keywords = [kw for kw in financial_keywords if kw in text_lower]
        
        return found_keywords[:5]  # Top 5 keywords

    def get_recent_news(self, query, limit=10):
        """Get recent news for a query."""
        if query not in self.news_buffers:
            return []
        
        buffer = self.news_buffers[query]
        return list(buffer)[-limit:]

    def get_market_moving_news(self, query, hours_back=24):
        """Get market-moving news from recent hours."""
        if query not in self.news_buffers:
            return []
        
        buffer = self.news_buffers[query]
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        
        recent_news = []
        for article in buffer:
            published = datetime.fromisoformat(article['published_at'].replace('Z', '+00:00'))
            if published > cutoff_time and article.get('is_market_moving', False):
                recent_news.append(article)
        
        # Sort by impact score and recency
        recent_news.sort(key=lambda x: (x['market_impact_score'], x['published_at']), reverse=True)
        
        return recent_news[:10]

    def get_sentiment_summary(self, query, hours_back=24):
        """Get sentiment summary for recent news."""
        market_news = self.get_market_moving_news(query, hours_back)
        
        if not market_news:
            return {
                'average_sentiment': 0,
                'sentiment_distribution': {'positive': 0, 'neutral': 0, 'negative': 0},
                'total_articles': 0
            }
        
        sentiments = [article['sentiment']['vader_compound'] for article in market_news]
        avg_sentiment = sum(sentiments) / len(sentiments)
        
        # Distribution
        positive = sum(1 for s in sentiments if s > 0.1)
        negative = sum(1 for s in sentiments if s < -0.1)
        neutral = len(sentiments) - positive - negative
        
        return {
            'average_sentiment': avg_sentiment,
            'sentiment_distribution': {
                'positive': positive,
                'neutral': neutral,
                'negative': negative
            },
            'total_articles': len(market_news)
        }

# Global instance
streaming_news_analyzer = StreamingNewsAnalyzer()

if __name__ == "__main__":
    # Example usage
    def news_listener(query, article):
        print(f"New article for {query}: {article['title']} (sentiment: {article['sentiment']['vader_compound']:.2f})")
    
    analyzer = StreamingNewsAnalyzer()
    analyzer.add_news_listener(news_listener)
    analyzer.start_news_streaming(['AAPL', 'stock market'])
    
    # Run for a bit
    time.sleep(30)
    analyzer.stop_news_streaming()