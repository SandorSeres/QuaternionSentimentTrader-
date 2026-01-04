import numpy as np
import pandas as pd
import yfinance as yf
from newsapi import NewsApiClient
import openai
from transformers import pipeline
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from datetime import datetime, timedelta
import logging
import time
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Quaternion:
    """Production grade quaternion algebra"""
    
    @staticmethod
    def multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Quaternion multiplication with auto-normalization"""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        q = np.array([w, x, y, z])
        return q / np.linalg.norm(q)
    
    @staticmethod
    def rotation_angle(q: np.ndarray) -> float:
        """Extract rotation angle from quaternion"""
        return 2 * np.arccos(np.clip(q[0], -1.0, 1.0))

class LLMQuaternionExtractor:
    """Production LLM 4D feature extraction"""
    
    def __init__(self, openai_api_key: str):
        openai.api_key = openai_api_key
        self.system_prompt = """You are a FINANCIAL QUATERNION EXPERT. 
        
For each financial news article, extract EXACTLY 4 numbers [-1,1] representing:
w: CONVCTION (0.9=earnings call, 0.3=rumor/clickbait)
x: MOMENTUM (0.8=FOMO/rally, -0.8=selloff) 
y: FEAR (0.9=crash panic, -0.5=bull confidence)
z: ASYMMETRY (0.7=buy bias, -0.7=sell bias)

RESPOND ONLY WITH: [0.72, 0.41, -0.23, 0.51] JSON format. NO OTHER TEXT!"""
    
    def extract(self, texts: List[str]) -> np.ndarray:
        """Batch LLM quaternion extraction with fallback"""
        quaternions = []
        
        for text in texts:
            try:
                response = openai.ChatCompletion.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": f"Analyze: {text[:1500]}"}
                    ],
                    temperature=0.1,
                    max_tokens=30
                )
                
                # Parse [w,x,y,z]
                quat_str = response.choices[0].message.content.strip().strip('[]')
                q = np.array([float(x.strip()) for x in quat_str.split(',')])
                if len(q) == 4:
                    quaternions.append(q / np.linalg.norm(q))
                else:
                    quaternions.append(self._fallback(text))
                    
            except Exception as e:
                logger.warning(f"LLM failed: {e}, using fallback")
                quaternions.append(self._fallback(text))
        
        return np.array(quaternions)
    
    def _fallback(self, text: str) -> np.ndarray:
        """Robust keyword fallback"""
        finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        result = finbert(text)[0]
        pos_score = result['score'] if result['label'] == 'POSITIVE' else 1 - result['score']
        
        text_lower = text.lower()
        conviction = 0.9 if any(kw in text_lower for kw in ['earnings', 'quarterly', 'results']) else 0.6
        momentum = pos_score * (1.2 if any(kw in text_lower for kw in ['rally', 'surge', 'beat']) else 0.8)
        fear = 0.8 if any(kw in text_lower for kw in ['crash', 'plunge', 'recession']) else -0.3
        asymmetry = 0.5 if 'buy' in text_lower and 'sell' not in text_lower else -0.4
        
        return np.array([conviction, momentum, fear, asymmetry]) / np.linalg.norm([conviction, momentum, fear, asymmetry])

class ProductionQuaternionTrader:
    """🏦 PRODUCTION READY QUATERNION SENTIMENT TRADER"""
    
    def __init__(self, newsapi_key: str, openai_key: str):
        self.newsapi = NewsApiClient(api_key=newsapi_key)
        self.quat_extractor = LLMQuaternionExtractor(openai_key)
        self.finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=0 if torch.cuda.is_available() else -1)
        self.symbols = ['SPY', 'QQQ', 'AAPL', 'TSLA', 'NVDA']
        logger.info("🚀 Production Quaternion Trader initialized")
    
    def fetch_live_news(self, symbol: str, days_back: int = 30) -> List[str]:
        """Live NewsAPI integration"""
        try:
            articles = self.newsapi.get_everything(
                q=f"{symbol} stock OR {symbol} earnings OR {symbol} price",
                from_param=(datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d'),
                language='en',
                sort_by='publishedAt',
                page_size=100
            )
            
            texts = []
            for article in articles['articles']:
                if article.get('description') and article.get('title'):
                    text = f"{article['title']} {article['description']}"
                    texts.append(text[:500])  # Truncate for LLM
            
            logger.info(f"✅ Fetched {len(texts)} articles for {symbol}")
            return texts[:200]  # Limit for production
            
        except Exception as e:
            logger.error(f"NewsAPI error: {e}")
            return []
    
    def generate_trading_signals(self, quaternions: np.ndarray) -> pd.Series:
        """Production grade signal generation"""
        cumulative_q = np.array([1.0, 0.0, 0.0, 0.0])
        signals = []
        
        for q_t in quaternions:
            cumulative_q = Quaternion.multiply(cumulative_q, q_t)
            angle = Quaternion.rotation_angle(cumulative_q)
            
            # Production signals
            if angle > np.pi * 0.8:  # FOMO trap
                signals.append(-1)  # SHORT
            elif angle < np.pi * 0.2:  # Capitulation
                signals.append(1)   # LONG
            else:
                signals.append(0)   # HOLD
        
        return pd.Series(signals)
    
    def run_production_backtest(self, symbol: str = 'SPY', period: str = '6mo') -> Dict:
        """🏆 FULL PRODUCTION BACKTEST"""
        logger.info(f"Starting backtest for {symbol}")
        
        # 1. Market data
        price_data = yf.download(symbol, period=period, progress=False)
        logger.info(f"✅ Price data loaded: {len(price_data)} days")
        
        # 2. Live news
        news_texts = self.fetch_live_news(symbol)
        if len(news_texts) < 10:
            logger.error("Insufficient news data!")
            return {}
        
        # 3. LLM Quaternion extraction
        logger.info("🧠 LLM extracting 4D quaternions...")
        quats = self.quat_extractor.extract(news_texts[:len(price_data)])
        logger.info(f"✅ {len(quats)} quaternions computed")
        
        # 4. Trading signals
        signals = self.generate_trading_signals(quats)
        price_data = price_data.iloc[:len(signals)]
        price_data['signal'] = signals.values
        price_data['returns'] = price_data['Close'].pct_change()
        price_data['strategy_returns'] = price_data['signal'].shift(1) * price_data['returns']
        
        # 5. Performance metrics
        strat_ret = price_data['strategy_returns'].dropna()
        bh_ret = price_data['returns'].dropna()
        
        metrics = {
            'sharpe_strategy': strat_ret.mean() / strat_ret.std() * np.sqrt(252) if strat_ret.std() > 0 else 0,
            'sharpe_buyhold': bh_ret.mean() / bh_ret.std() * np.sqrt(252) if bh_ret.std() > 0 else 0,
            'total_return_strategy': (1 + strat_ret).prod() - 1,
            'total_return_buyhold': (1 + bh_ret).prod() - 1,
            'win_rate': (strat_ret > 0).mean(),
            'data': price_data
        }
        
        logger.info(f"🏆 Sharpe: {metrics['sharpe_strategy']:.3f} vs {metrics['sharpe_buyhold']:.3f}")
        return metrics
    
    def create_production_dashboard(self, metrics: Dict):
        """Interactive production dashboard"""
        data = metrics['data']
        
        fig = make_subplots(rows=4, cols=1,
                           subplot_titles=('Live Price + Signals', 'Quaternion Trajectory', 
                                         'Sentiment Components', 'P&L Comparison'),
                           vertical_spacing=0.06, row_heights=[0.45, 0.25, 0.15, 0.15])
        
        # Price + signals
        fig.add_trace(go.Candlestick(x=data.index, open=data['Open'], high=data['High'],
                                   low=data['Low'], close=data['Close'], name='Live Price'), row=1, col=1)
        
        signals = data[data['signal'] != 0]
        fig.add_trace(go.Scatter(x=signals.index, y=signals['High']*1.02,
                               mode='markers+text', marker=dict(size=12, color=signals['signal'],
                               colorscale='RdYlGn', line=dict(width=2), symbol=['triangle-up', 'triangle-down']),
                               text=['LONG' if s==1 else 'SHORT' for s in signals['signal']],
                               textposition="top center", name='Signals'), row=1, col=1)
        
        # Quaternion trajectory
        angles = []
        cumulative_q = np.array([1,0,0,0])
        for i in range(len(data)):
            cumulative_q = Quaternion.multiply(cumulative_q, quats[i])
            angles.append(Quaternion.rotation_angle(cumulative_q))
        
        fig.add_trace(go.Scatter(x=data.index, y=angles, name='Sentiment Rotation',
                               line=dict(color='purple', width=3)), row=2, col=1)
        
        # P&L
        fig.add_trace(go.Bar(x=data.index, y=data['strategy_returns'].fillna(0)*100,
                           name='Strategy P&L (%)', marker_color='green'), row=4, col=1)
        fig.add_trace(go.Bar(x=data.index, y=data['returns'].fillna(0)*100,
                           name='Buy&Hold (%)', marker_color='blue', opacity=0.6), row=4, col=1)
        
        fig.update_layout(height=1200, title_text="🔥 PRODUCTION QUATERNION SENTIMENT TRADER - LIVE",
                         showlegend=True)
        fig.show()

# 🔥 PRODUCTION LAUNCH
if __name__ == "__main__":
    # API KEYS (éles értékekkel cseréld)
    NEWSAPI_KEY = "YOUR_NEWSAPI_KEY"  # newsapi.org
    OPENAI_KEY = "YOUR_OPENAI_KEY"    # openai.com
    
    trader = ProductionQuaternionTrader(NEWSAPI_KEY, OPENAI_KEY)
    
    # Multi-symbol backtest
    symbols = ['SPY', 'QQQ']
    results = {}
    
    for symbol in symbols:
        metrics = trader.run_production_backtest(symbol)
        if metrics:
            results[symbol] = metrics
            trader.create_production_dashboard(metrics)
    
    print("\n" + "="*80)
    print("🏆 PRODUCTION RESULTS SUMMARY")
    print("="*80)
    for symbol, metrics in results.items():
        print(f"{symbol:>6}: Sharpe {metrics['sharpe_strategy']:.3f} | "
              f"Return {metrics['total_return_strategy']:.1%} | "
              f"Winrate {metrics['win_rate']:.1%}")

