"""
Machine Learning Models สำหรับวิเคราะห์กราฟ XAUUSD
ใช้ XGBoost, LSTM และ Ensemble
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle
import os

class TradingMLModel:
    """Base class สำหรับ ML models"""
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.models_dir = 'models'
        os.makedirs(self.models_dir, exist_ok=True)
    
    def prepare_features(self, indicators: dict) -> np.ndarray:
        """เตรียม features จาก indicators"""
        features = []
        
        # Price features
        if indicators.get('current_price'):
            features.append(indicators['current_price'])
        if indicators.get('high'):
            features.append(indicators['high'])
        if indicators.get('low'):
            features.append(indicators['low'])
        
        # Momentum features
        if indicators.get('rsi') is not None:
            features.append(indicators['rsi'])
        if indicators.get('stoch_k') is not None:
            features.append(indicators['stoch_k'])
        if indicators.get('stoch_d') is not None:
            features.append(indicators['stoch_d'])
        if indicators.get('roc') is not None:
            features.append(indicators['roc'])
        
        # Trend features
        if indicators.get('sma_20') is not None and indicators.get('current_price'):
            features.append(indicators['current_price'] - indicators['sma_20'])
        if indicators.get('sma_50') is not None and indicators.get('current_price'):
            features.append(indicators['current_price'] - indicators['sma_50'])
        if indicators.get('ema_12') is not None and indicators.get('ema_26') is not None:
            features.append(indicators['ema_12'] - indicators['ema_26'])
        if indicators.get('adx') is not None:
            features.append(indicators['adx'])
        
        # MACD features
        if indicators.get('macd') is not None:
            features.append(indicators['macd'])
        if indicators.get('macd_signal') is not None:
            features.append(indicators['macd_signal'])
        if indicators.get('macd_histogram') is not None:
            features.append(indicators['macd_histogram'])
        
        # Volatility features
        if indicators.get('atr_14') is not None:
            features.append(indicators['atr_14'])
        if indicators.get('bb_width') is not None:
            features.append(indicators['bb_width'])
        
        # Delta features
        if indicators.get('delta_rsi') is not None:
            features.append(indicators['delta_rsi'])
        if indicators.get('delta_close') is not None:
            features.append(indicators['delta_close'])
        
        return np.array(features).reshape(1, -1) if features else np.array([]).reshape(1, 0)
    
    def predict_direction(self, indicators: dict) -> dict:
        """ทำนายทิศทาง (ต้อง train model ก่อน)"""
        if not self.is_trained:
            return {'direction': None, 'confidence': 0, 'method': 'rule_based'}
        
        try:
            features = self.prepare_features(indicators)
            if features.size == 0:
                return {'direction': None, 'confidence': 0, 'method': 'no_features'}
            
            # Scale features (ต้อง fit ก่อน ถ้ายังไม่ได้ fit)
            try:
                features_scaled = self.scaler.transform(features)
            except:
                # ถ้ายังไม่ได้ fit ให้ fit ก่อน
                self.scaler.fit(features)
                features_scaled = self.scaler.transform(features)
            
            # Predict
            if self.model_type == 'xgboost' and self.model is not None:
                try:
                    prediction = self.model.predict(features_scaled)[0]
                    proba = self.model.predict_proba(features_scaled)[0]
                    confidence = max(proba) * 100
                    direction = 'UP' if prediction == 1 else 'DOWN'
                except:
                    # Fallback ถ้า model ไม่รองรับ predict_proba
                    prediction = self.model.predict(features_scaled)[0]
                    confidence = 60  # default confidence
                    direction = 'UP' if prediction == 1 else 'DOWN'
            elif self.model is not None:
                # สำหรับ models อื่นๆ
                prediction = self.model.predict(features_scaled)[0]
                confidence = 50  # default
                direction = 'UP' if prediction > 0 else 'DOWN'
            else:
                return {'direction': None, 'confidence': 0, 'method': 'no_model'}
            
            return {
                'direction': direction,
                'confidence': float(confidence),
                'method': 'ml_model'
            }
        except Exception as e:
            print(f"ML prediction error: {e}")
            return {'direction': None, 'confidence': 0, 'method': 'error'}
    
    def save_model(self, filename: str):
        """บันทึก model"""
        try:
            filepath = os.path.join(self.models_dir, filename)
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'model_type': self.model_type
                }, f)
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    def load_model(self, filename: str):
        """โหลด model"""
        try:
            filepath = os.path.join(self.models_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    self.model = data['model']
                    self.scaler = data['scaler']
                    self.model_type = data.get('model_type', 'xgboost')
                    self.is_trained = True
                return True
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

