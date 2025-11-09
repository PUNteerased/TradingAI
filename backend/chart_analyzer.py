import cv2
import numpy as np
from PIL import Image
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import os
import json
import sys

# Fix Unicode encoding for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

class ChartAnalyzer:
    def __init__(self):
        self.market_indicators = {}  # Initialize ก่อน
        self.market_data = {}
        self.datasets_loaded = False
        self.ml_model = None  # สำหรับ ML model
        self.load_datasets()
        self.setup_model()
        self.setup_ml_model()
        
    def load_datasets(self):
        """โหลด dataset สำหรับการวิเคราะห์ - ใช้ข้อมูล OHLC แบบละเอียด"""
        # สร้างโฟลเดอร์สำหรับ datasets
        os.makedirs('datasets', exist_ok=True)
        
        # ลองโหลดจากไฟล์ที่บันทึกไว้ก่อน (อาจมาจาก archive.zip)
        dataset_path = os.path.join('datasets', 'market_data.json')
        
        # ถ้าไม่มี dataset ให้ลอง extract จาก archive.zip
        if not os.path.exists(dataset_path):
            archive_paths = [
                'archive.zip',
                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'archive.zip'),
                '../archive.zip'
            ]
            for archive_path in archive_paths:
                if os.path.exists(archive_path):
                    print(f"[INFO] Found archive.zip, extracting dataset...")
                    try:
                        from extract_dataset import extract_archive, process_extracted_dataset
                        extract_to = os.path.join('datasets', 'extracted')
                        if extract_archive(archive_path, extract_to):
                            process_extracted_dataset(extract_to, dataset_path)
                    except Exception as e:
                        print(f"[WARNING] Could not extract from archive: {e}")
                    break
        
        if os.path.exists(dataset_path):
            try:
                with open(dataset_path, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)
                    # แปลงกลับเป็น DataFrame
                    # รองรับทั้ง forex, crypto, indices และ other categories
                    for category in ['forex', 'crypto', 'indices', 'other']:
                        if category in saved_data:
                            for symbol, data_dict in saved_data[category].items():
                                if 'data' in data_dict:
                                    # แปลง data เป็น DataFrame
                                    data_records = data_dict['data']
                                    if isinstance(data_records, list) and len(data_records) > 0:
                                        # ใช้แค่ข้อมูลล่าสุด (100,000 records) เพื่อประหยัด memory
                                        if len(data_records) > 100000:
                                            print(f"[INFO] Limiting {symbol} to 100,000 most recent records (from {len(data_records)} total)")
                                            data_records = data_records[-100000:]
                                        
                                        df = pd.DataFrame(data_records)
                                        
                                        # ตรวจสอบว่ามี index column หรือไม่
                                        if 'Date' in df.columns:
                                            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                                            df = df.dropna(subset=['Date'])
                                            df.set_index('Date', inplace=True)
                                        elif 'datetime' in df.columns:
                                            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
                                            df = df.dropna(subset=['datetime'])
                                            df.set_index('datetime', inplace=True)
                                        # ถ้าไม่มี Date column ให้ใช้ integer index
                                        
                                        # แปลง OHLC เป็น numeric
                                        for col in ['Open', 'High', 'Low', 'Close']:
                                            if col in df.columns:
                                                df[col] = pd.to_numeric(df[col], errors='coerce')
                                        
                                        # ลบ rows ที่มี NaN ใน OHLC
                                        df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
                                        
                                        if not df.empty:
                                            self.market_data[symbol] = df
                                            print(f"[OK] Loaded {symbol}: {len(df)} records")
                    self.datasets_loaded = True
                    print(f"[OK] Loaded {len(self.market_data)} symbols from saved datasets")
                    return
            except Exception as e:
                print(f"[WARNING] Could not load saved datasets: {e}")
        
        # ถ้าไม่มีไฟล์ ให้โหลดจาก yfinance - เน้นแค่ XAUUSD
        try:
            print("[INFO] Loading XAUUSD (Gold) data from yfinance...")
            
            # เน้นแค่ XAUUSD (Gold Futures) - โหลดข้อมูลมากขึ้น
            symbol = 'GC=F'  # Gold Futures
            try:
                ticker = yf.Ticker(symbol)
                # โหลดข้อมูล 1 ปีเพื่อใช้ในการวิเคราะห์
                hist = ticker.history(period="1y")
                if not hist.empty:
                    self.market_data['XAUUSD'] = hist
                    print(f"[OK] Loaded XAUUSD data: {len(hist)} records")
                    
                    # คำนวณ technical indicators จากข้อมูลจริง
                    self.calculate_market_indicators()
            except Exception as e:
                print(f"[WARNING] Could not load XAUUSD: {e}")
            
            self.datasets_loaded = len(self.market_data) > 0
        except Exception as e:
            print(f"[WARNING] Could not load external datasets: {e}")
            self.datasets_loaded = False
    
    def calculate_market_indicators(self):
        """คำนวณ technical indicators จากข้อมูลราคาจริง - Feature Engineering แบบละเอียด"""
        if 'XAUUSD' not in self.market_data or self.market_data['XAUUSD'].empty:
            self.market_indicators = {}
            return
        
        df = self.market_data['XAUUSD'].copy()
        
        # กรอง outlier และ missing data
        df = df.dropna()
        if df.empty:
            self.market_indicators = {}
            return
        
        # คำนวณ ATR (Average True Range)
        high_low = df['High'] - df['Low']
        high_close = abs(df['High'] - df['Close'].shift())
        low_close = abs(df['Low'] - df['Close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr_14 = tr.rolling(14).mean()
        atr_20 = tr.rolling(20).mean()
        
        # คำนวณ RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        # ป้องกัน division by zero
        loss_safe = loss.replace(0, np.nan)
        rs = gain / loss_safe
        # ป้องกัน infinity และ NaN
        rs_safe = rs.replace([np.inf, -np.inf], 0).fillna(0)
        rsi = 100 - (100 / (1 + rs_safe.replace(0, np.nan).fillna(1)))
        
        # คำนวณ Moving Averages
        sma_20 = df['Close'].rolling(20).mean()
        sma_50 = df['Close'].rolling(50).mean()
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        
        # คำนวณ MACD
        macd_line = ema_12 - ema_26
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        macd_histogram = macd_line - macd_signal
        
        # คำนวณ ADX (Average Directional Index)
        high_diff = df['High'].diff()
        low_diff = -df['Low'].diff()
        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
        tr_smooth = tr.rolling(14).mean()
        # ป้องกัน division by zero
        tr_smooth_safe = tr_smooth.replace(0, np.nan)
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr_smooth_safe)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr_smooth_safe)
        # ป้องกัน division by zero สำหรับ DX
        di_sum = plus_di + minus_di
        dx = 100 * abs(plus_di - minus_di) / di_sum.replace(0, np.nan)
        adx = dx.rolling(14).mean()
        
        # คำนวณ Bollinger Bands
        sma_bb = df['Close'].rolling(20).mean()
        std_bb = df['Close'].rolling(20).std()
        bb_upper = sma_bb + (std_bb * 2)
        bb_lower = sma_bb - (std_bb * 2)
        # ป้องกัน division by zero
        bb_width = (bb_upper - bb_lower) / sma_bb.replace(0, np.nan)
        
        # คำนวณ Stochastic Oscillator
        low_14 = df['Low'].rolling(14).min()
        high_14 = df['High'].rolling(14).max()
        # ป้องกัน division by zero
        stoch_denom = (high_14 - low_14).replace(0, np.nan)
        stoch_k = 100 * ((df['Close'] - low_14) / stoch_denom)
        stoch_d = stoch_k.rolling(3).mean()
        
        # คำนวณ ROC (Rate of Change)
        # ป้องกัน division by zero
        close_shifted = df['Close'].shift(10)
        roc = ((df['Close'] - close_shifted) / close_shifted.replace(0, np.nan)) * 100
        
        # คำนวณการเปลี่ยนแปลง (Delta)
        delta_rsi = rsi.diff()
        delta_close = df['Close'].diff()
        delta_atr = atr_14.diff()
        
        # บันทึก indicators ทั้งหมด
        self.market_indicators = {
            # Price Data
            'current_price': float(df['Close'].iloc[-1]) if not df.empty else None,
            'open': float(df['Open'].iloc[-1]) if not df.empty else None,
            'high': float(df['High'].iloc[-1]) if not df.empty else None,
            'low': float(df['Low'].iloc[-1]) if not df.empty else None,
            'high_52w': float(df['High'].max()) if not df.empty else None,
            'low_52w': float(df['Low'].min()) if not df.empty else None,
            
            # Volatility
            'atr_14': float(atr_14.iloc[-1]) if not atr_14.empty and not pd.isna(atr_14.iloc[-1]) else None,
            'atr_20': float(atr_20.iloc[-1]) if not atr_20.empty and not pd.isna(atr_20.iloc[-1]) else None,
            
            # Momentum
            'rsi': float(rsi.iloc[-1]) if not rsi.empty and not pd.isna(rsi.iloc[-1]) else None,
            'stoch_k': float(stoch_k.iloc[-1]) if not stoch_k.empty and not pd.isna(stoch_k.iloc[-1]) else None,
            'stoch_d': float(stoch_d.iloc[-1]) if not stoch_d.empty and not pd.isna(stoch_d.iloc[-1]) else None,
            'roc': float(roc.iloc[-1]) if not roc.empty and not pd.isna(roc.iloc[-1]) else None,
            
            # Trend
            'sma_20': float(sma_20.iloc[-1]) if not sma_20.empty and not pd.isna(sma_20.iloc[-1]) else None,
            'sma_50': float(sma_50.iloc[-1]) if not sma_50.empty and not pd.isna(sma_50.iloc[-1]) else None,
            'ema_12': float(ema_12.iloc[-1]) if not ema_12.empty and not pd.isna(ema_12.iloc[-1]) else None,
            'ema_26': float(ema_26.iloc[-1]) if not ema_26.empty and not pd.isna(ema_26.iloc[-1]) else None,
            'adx': float(adx.iloc[-1]) if not adx.empty and not pd.isna(adx.iloc[-1]) else None,
            
            # MACD
            'macd': float(macd_line.iloc[-1]) if not macd_line.empty and not pd.isna(macd_line.iloc[-1]) else None,
            'macd_signal': float(macd_signal.iloc[-1]) if not macd_signal.empty and not pd.isna(macd_signal.iloc[-1]) else None,
            'macd_histogram': float(macd_histogram.iloc[-1]) if not macd_histogram.empty and not pd.isna(macd_histogram.iloc[-1]) else None,
            
            # Bollinger Bands
            'bb_upper': float(bb_upper.iloc[-1]) if not bb_upper.empty and not pd.isna(bb_upper.iloc[-1]) else None,
            'bb_lower': float(bb_lower.iloc[-1]) if not bb_lower.empty and not pd.isna(bb_lower.iloc[-1]) else None,
            'bb_width': float(bb_width.iloc[-1]) if not bb_width.empty and not pd.isna(bb_width.iloc[-1]) else None,
            
            # Delta (การเปลี่ยนแปลง)
            'delta_rsi': float(delta_rsi.iloc[-1]) if not delta_rsi.empty and not pd.isna(delta_rsi.iloc[-1]) else None,
            'delta_close': float(delta_close.iloc[-1]) if not delta_close.empty and not pd.isna(delta_close.iloc[-1]) else None,
            'delta_atr': float(delta_atr.iloc[-1]) if not delta_atr.empty and not pd.isna(delta_atr.iloc[-1]) else None,
        }
        
        indicator_count = len([k for k, v in self.market_indicators.items() if v is not None])
        print(f"[OK] Calculated {indicator_count} market indicators from real OHLC data")
    
    def setup_model(self):
        """ตั้งค่า model สำหรับวิเคราะห์กราฟ"""
        # ใช้ image processing และ pattern recognition ด้วย OpenCV
        print("[INFO] AI Model initialized (using OpenCV)")
    
    def setup_ml_model(self):
        """ตั้งค่า ML model (XGBoost)"""
        try:
            from ml_models import TradingMLModel
            self.ml_model = TradingMLModel(model_type='xgboost')
            # ลองโหลด model ที่ train ไว้แล้ว
            if self.ml_model.load_model('xauusd_model.pkl'):
                print("[OK] Loaded trained ML model")
            else:
                print("[INFO] ML model not found, using rule-based analysis")
        except ImportError:
            print("[WARNING] ML models not available, using rule-based analysis")
            self.ml_model = None
    
    def is_valid_chart(self, image):
        """ตรวจสอบว่าเป็นกราฟเทรดจริงหรือไม่"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        # ตรวจสอบขนาดภาพ (กราฟเทรดมักมีขนาดพอสมควร)
        if width < 200 or height < 200:
            return False, "รูปภาพเล็กเกินไป"
        
        # ตรวจสอบว่ามีเส้นกราฟหรือไม่ (ใช้ edge detection)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (width * height)
        
        # กราฟเทรดควรมี edge density อยู่ในช่วงที่เหมาะสม (ไม่น้อยเกินไป ไม่มากเกินไป)
        if edge_density < 0.01:  # น้อยเกินไป = อาจเป็นรูปธรรมดา
            return False, "ไม่พบเส้นกราฟที่ชัดเจน"
        if edge_density > 0.5:  # มากเกินไป = อาจเป็นรูปถ่ายหรือรูปอื่น
            return False, "รูปภาพนี้ไม่ใช่กราฟเทรด"
        
        # ตรวจสอบว่ามีเส้นแนวนอนหรือแนวตั้ง (กราฟเทรดมักมี grid lines)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                                minLineLength=30, maxLineGap=10)
        
        if lines is None or len(lines) < 5:
            return False, "ไม่พบโครงสร้างกราฟที่ชัดเจน"
        
        # ตรวจสอบว่ามีเส้นแนวตั้งหรือแนวนอน (grid lines)
        horizontal_lines = 0
        vertical_lines = 0
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            if angle < 10 or angle > 170:  # แนวนอน
                horizontal_lines += 1
            elif 80 < angle < 100:  # แนวตั้ง
                vertical_lines += 1
        
        # กราฟเทรดควรมีทั้งเส้นแนวนอนและแนวตั้ง (grid)
        if horizontal_lines < 2 or vertical_lines < 2:
            return False, "ไม่พบโครงสร้างกราฟ (grid lines) ที่ชัดเจน"
        
        return True, "เป็นกราฟเทรด"
    
    def detect_chart_patterns(self, image):
        """ตรวจจับรูปแบบกราฟ"""
        # แปลงเป็น grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # ตรวจจับเส้น trend ด้วยวิธีที่ดีขึ้น
        edges = cv2.Canny(gray, 50, 150)
        
        # ใช้ HoughLinesP ที่ปรับปรุงแล้ว
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, 
                                minLineLength=min(image.shape[1]//10, 50), 
                                maxLineGap=15)
        
        # วิเคราะห์ทิศทาง
        up_count = 0
        down_count = 0
        horizontal_count = 0
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                
                # กรองเส้น grid ออก (แนวนอน/แนวตั้ง)
                if abs(angle) < 10 or abs(angle) > 170 or (80 < abs(angle) < 100):
                    horizontal_count += 1
                    continue
                
                if -45 < angle < 45:  # เส้นขึ้น
                    up_count += 1
                elif 135 < abs(angle) < 180 or -180 < angle < -135:  # เส้นลง
                    down_count += 1
        
        # ตรวจจับ candlestick patterns (ถ้ามี)
        # หา regions ที่มีสีแตกต่างกัน (candlesticks)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        
        # หา peaks ที่ชัดเจน
        peaks = []
        for i in range(1, 255):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > np.max(hist) * 0.1:
                peaks.append(i)
        
        # วิเคราะห์ trend จากเส้นที่เหลือ (ไม่นับ grid)
        total_trend_lines = up_count + down_count
        if total_trend_lines == 0:
            trend = 'UP'  # default
        else:
            trend = 'UP' if up_count > down_count else 'DOWN'
        
        return {
            'up_lines': up_count,
            'down_lines': down_count,
            'horizontal_lines': horizontal_count,
            'peaks': len(peaks),
            'trend': trend,
            'total_trend_lines': total_trend_lines
        }
    
    def calculate_technical_indicators(self, image):
        """คำนวณ technical indicators จากกราฟ"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # หา high, low, close จากกราฟ
        height, width = gray.shape
        top_pixels = gray[:height//3, :].flatten()
        middle_pixels = gray[height//3:2*height//3, :].flatten()
        bottom_pixels = gray[2*height//3:, :].flatten()
        
        # ประมาณค่า price levels
        high = np.percentile(top_pixels, 10)  # สีเข้ม = ราคาสูง
        low = np.percentile(bottom_pixels, 90)  # สีอ่อน = ราคาต่ำ
        close = np.median(middle_pixels)
        
        # คำนวณ RSI (simplified)
        if high != low:
            rsi = ((close - low) / (high - low)) * 100
        else:
            rsi = 50
        
        # คำนวณ Moving Average
        ma = np.mean(middle_pixels)
        
        return {
            'high': float(high),
            'low': float(low),
            'close': float(close),
            'rsi': float(rsi),
            'ma': float(ma)
        }
    
    def calculate_tp_sl_with_atr(self, direction, current_price, atr):
        """คำนวณ TP1, TP2, TP3 และ SL สำหรับ XAUUSD โดยใช้ ATR"""
        if direction == 'UP':
            # Long position สำหรับ XAUUSD
            tp1 = current_price + (atr * 1.0)
            tp2 = current_price + (atr * 2.0)
            tp3 = current_price + (atr * 3.5)
            sl = current_price - (atr * 0.5)
        else:
            # Short position สำหรับ XAUUSD
            tp1 = current_price - (atr * 1.0)
            tp2 = current_price - (atr * 2.0)
            tp3 = current_price - (atr * 3.5)
            sl = current_price + (atr * 0.5)
        
        # ปรับให้เป็นทศนิยม 2 ตำแหน่ง (ทองคำใช้ 2 ตำแหน่ง)
        return {
            'tp1': round(tp1, 2),
            'tp2': round(tp2, 2),
            'tp3': round(tp3, 2),
            'sl': round(sl, 2)
        }
    
    def analyze_chart(self, image_path):
        """วิเคราะห์กราฟและส่งคืนผลลัพธ์"""
        try:
            # อ่านรูปภาพ
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError("ไม่สามารถอ่านรูปภาพได้")
            
            # ตรวจสอบว่าเป็นกราฟเทรดจริงหรือไม่
            is_valid, validation_message = self.is_valid_chart(image)
            
            if not is_valid:
                return {
                    'direction': None,
                    'tp1': None,
                    'tp2': None,
                    'tp3': None,
                    'sl': None,
                    'confidence': 0,
                    'analysis': f'**ไม่สามารถวิเคราะห์ได้**\n\n{validation_message}\n\nกรุณาส่งรูปกราฟ XAUUSD จาก MT5 ที่ชัดเจน\n\n**คำแนะนำ:**\n- ใช้รูปกราฟเทรดจาก MT5 เท่านั้น\n- ควรเห็นเส้นกราฟและ grid lines ชัดเจน\n- หลีกเลี่ยงรูปถ่ายหรือรูปอื่นๆ'
                }
            
            # ตรวจจับรูปแบบ
            patterns = self.detect_chart_patterns(image)
            
            # ตรวจสอบว่ามีข้อมูลเพียงพอหรือไม่
            if patterns['total_trend_lines'] < 3:
                return {
                    'direction': None,
                    'tp1': None,
                    'tp2': None,
                    'tp3': None,
                    'sl': None,
                    'confidence': 0,
                    'analysis': '**ไม่สามารถวิเคราะห์ได้**\n\nไม่พบเส้นกราฟที่ชัดเจนเพียงพอ\n\nกรุณาส่งรูปกราฟ XAUUSD จาก MT5 ที่:\n- มีเส้นกราฟชัดเจน\n- มี grid lines\n- ไม่เบลอหรือมืดเกินไป'
                }
            
            # คำนวณ technical indicators
            indicators = self.calculate_technical_indicators(image)
            
            # ใช้ข้อมูลราคาจริงจาก dataset ถ้ามี (Feature Engineering)
            if self.market_indicators and self.market_indicators.get('current_price'):
                # ใช้ราคาจริงจาก dataset
                current_price = self.market_indicators['current_price']
                
                # ใช้ Technical Indicators จาก dataset (ข้อมูลจริง)
                if self.market_indicators.get('rsi') is not None:
                    indicators['rsi'] = self.market_indicators['rsi']
                if self.market_indicators.get('adx') is not None:
                    indicators['adx'] = self.market_indicators['adx']
                if self.market_indicators.get('macd') is not None:
                    indicators['macd'] = self.market_indicators['macd']
                    indicators['macd_signal'] = self.market_indicators.get('macd_signal', 0)
                    indicators['macd_histogram'] = self.market_indicators.get('macd_histogram', 0)
            else:
                # ใช้ราคาปัจจุบัน (ประมาณจาก close) - fallback
                current_price = indicators['close']
            
            # กำหนดทิศทางด้วย Ensemble Method (ใช้หลาย indicators + ML model ถ้ามี)
            if self.ml_model and self.ml_model.is_trained:
                # ใช้ ML model prediction
                ml_result = self.ml_model.predict_direction(self.market_indicators)
                if ml_result.get('direction'):
                    # รวม ML prediction กับ rule-based
                    rule_direction = self.determine_direction_ensemble(patterns, indicators)
                    # ถ้า ML confidence สูง ใช้ ML, ไม่งั้นใช้ rule-based
                    if ml_result.get('confidence', 0) > 70:
                        direction = ml_result['direction']
                    else:
                        direction = rule_direction
                else:
                    direction = self.determine_direction_ensemble(patterns, indicators)
            else:
                direction = self.determine_direction_ensemble(patterns, indicators)
            
            # ใช้ ATR จาก dataset ถ้ามี
            if self.market_indicators and self.market_indicators.get('atr_14'):
                # ใช้ ATR จากข้อมูลจริง
                atr = self.market_indicators['atr_14']
            else:
                # ใช้ ATR จากกราฟ
                price_range = indicators['high'] - indicators['low']
                atr = price_range * 0.15
            
            # คำนวณความมั่นใจ (ปรับปรุงให้แม่นยำขึ้น)
            confidence = self.calculate_confidence(patterns, indicators)
            
            # คำนวณ TP/SL (ใช้ข้อมูลจริง)
            tp_sl = self.calculate_tp_sl_with_atr(direction, current_price, atr)
            
            # สร้างข้อความวิเคราะห์
            analysis = self.generate_analysis_text(direction, patterns, indicators, confidence)
            
            return {
                'direction': direction,
                'tp1': tp_sl['tp1'],
                'tp2': tp_sl['tp2'],
                'tp3': tp_sl['tp3'],
                'sl': tp_sl['sl'],
                'confidence': confidence,
                'analysis': analysis
            }
            
        except Exception as e:
            print(f"Error analyzing chart: {str(e)}")
            return {
                'direction': None,
                'tp1': None,
                'tp2': None,
                'tp3': None,
                'sl': None,
                'confidence': 0,
                'analysis': f'**เกิดข้อผิดพลาด**\n\n{str(e)}\n\nกรุณาลองส่งรูปใหม่ที่ชัดเจนกว่านี้'
            }
    
    def determine_direction_ensemble(self, patterns, indicators):
        """กำหนดทิศทางด้วย Ensemble Method (ใช้หลาย indicators) - Feature Engineering"""
        votes_up = 0
        votes_down = 0
        
        # Vote จาก Trend Lines
        if patterns['up_lines'] > patterns['down_lines']:
            votes_up += 2
        elif patterns['down_lines'] > patterns['up_lines']:
            votes_down += 2
        
        # Vote จาก RSI (ใช้ข้อมูลจริง)
        rsi_value = indicators.get('rsi', 50)
        if rsi_value > 70:
            votes_down += 2  # Overbought
        elif rsi_value < 30:
            votes_up += 2  # Oversold
        elif rsi_value > 50:
            votes_up += 1
        else:
            votes_down += 1
        
        # Vote จาก MACD (ถ้ามีจาก dataset)
        if indicators.get('macd') is not None and indicators.get('macd_signal') is not None:
            if indicators['macd'] > indicators['macd_signal']:
                votes_up += 1
            else:
                votes_down += 1
            
            # MACD Histogram
            if indicators.get('macd_histogram', 0) > 0:
                votes_up += 1
            else:
                votes_down += 1
        
        # Vote จาก ADX (ถ้ามี)
        if indicators.get('adx') is not None:
            adx_value = indicators['adx']
            if adx_value > 25:  # Strong trend
                if patterns['up_lines'] > patterns['down_lines']:
                    votes_up += 1
                else:
                    votes_down += 1
        
        # Vote จาก Stochastic (ถ้ามีจาก dataset)
        if self.market_indicators and self.market_indicators.get('stoch_k') is not None:
            stoch_k = self.market_indicators['stoch_k']
            if stoch_k > 80:
                votes_down += 1  # Overbought
            elif stoch_k < 20:
                votes_up += 1  # Oversold
        
        # กำหนดทิศทางจากเสียงส่วนใหญ่
        if votes_up > votes_down:
            return 'UP'
        elif votes_down > votes_up:
            return 'DOWN'
        else:
            # ถ้าเท่ากัน ใช้ trend จากกราฟ
            return patterns['trend']
    
    def calculate_confidence(self, patterns, indicators):
        """คำนวณความมั่นใจในการทำนาย (ปรับปรุงให้แม่นยำขึ้นด้วย Feature Engineering)"""
        confidence = 40  # เริ่มต้นที่ 40%
        
        # เพิ่มความมั่นใจตามจำนวนเส้น trend
        total_lines = patterns['total_trend_lines']
        if total_lines >= 10:
            confidence += 20
        elif total_lines >= 5:
            confidence += 15
        elif total_lines >= 3:
            confidence += 10
        
        # เพิ่มความมั่นใจตามความชัดเจนของทิศทาง
        line_diff = abs(patterns['up_lines'] - patterns['down_lines'])
        if total_lines > 0:
            line_ratio = line_diff / total_lines
            if line_ratio > 0.6:  # ทิศทางชัดเจน
                confidence += 15
            elif line_ratio > 0.4:
                confidence += 10
        
        # เพิ่มความมั่นใจตาม RSI (ใช้ข้อมูลจริง)
        rsi_value = indicators.get('rsi', 50)
        if rsi_value > 75 or rsi_value < 25:
            confidence += 20  # Extremely overbought/oversold
        elif rsi_value > 70 or rsi_value < 30:
            confidence += 15  # Overbought/oversold
        
        # เพิ่มความมั่นใจถ้ามีข้อมูลจาก dataset
        if self.market_indicators and self.market_indicators.get('current_price'):
            confidence += 10  # ใช้ข้อมูลจริง
        
        # เพิ่มความมั่นใจตาม ADX (ถ้ามี)
        if indicators.get('adx') is not None:
            adx_value = indicators['adx']
            if adx_value > 25:
                confidence += 10  # Strong trend
            elif adx_value > 20:
                confidence += 5
        
        # เพิ่มความมั่นใจตาม MACD (ถ้ามี)
        if indicators.get('macd') is not None and indicators.get('macd_signal') is not None:
            if abs(indicators['macd'] - indicators['macd_signal']) > 0.5:
                confidence += 5  # MACD divergence
        
        # เพิ่มความมั่นใจตาม peaks (support/resistance levels)
        if patterns['peaks'] > 5:
            confidence += 10
        elif patterns['peaks'] > 3:
            confidence += 5
        
        # ลดความมั่นใจถ้ามี grid lines น้อยเกินไป (อาจไม่ใช่กราฟ)
        if patterns.get('horizontal_lines', 0) < 2:
            confidence -= 10
        
        return min(90, max(45, confidence))
    
    def generate_analysis_text(self, direction, patterns, indicators, confidence):
        """สร้างข้อความวิเคราะห์สำหรับ XAUUSD"""
        direction_text = "ขึ้น" if direction == 'UP' else "ลง"
        
        text = f"**ผลการวิเคราะห์กราฟ XAUUSD (ทองคำ)**\n\n"
        text += f"**ทิศทาง:** {direction_text} ({direction})\n"
        text += f"**ความมั่นใจ:** {confidence}%\n\n"
        
        # แสดงข้อมูลจาก dataset ถ้ามี
        if self.market_indicators and self.market_indicators.get('current_price'):
            text += f"**ข้อมูลราคาจริง:**\n"
            text += f"- ราคาปัจจุบัน: {self.market_indicators['current_price']:.2f}\n"
            if self.market_indicators.get('rsi') is not None:
                text += f"- RSI (จากข้อมูลจริง): {self.market_indicators['rsi']:.2f}\n"
            if self.market_indicators.get('atr_14') is not None:
                text += f"- ATR (14): {self.market_indicators['atr_14']:.2f}\n"
            text += "\n"
        
        text += f"**Technical Indicators (จากกราฟ):**\n"
        text += f"- RSI: {indicators['rsi']:.2f}\n"
        text += f"- Price Range: {indicators['high']:.2f} - {indicators['low']:.2f}\n\n"
        
        text += f"**รูปแบบกราฟ:**\n"
        text += f"- เส้น Trend ขึ้น: {patterns['up_lines']} เส้น\n"
        text += f"- เส้น Trend ลง: {patterns['down_lines']} เส้น\n"
        text += f"- จุดสำคัญ: {patterns['peaks']} จุด\n\n"
        
        rsi_value = indicators.get('rsi', 50)
        if rsi_value > 70:
            text += "**คำเตือน:** RSI อยู่ในระดับ Overbought - อาจมีการปรับตัวลง\n"
        elif rsi_value < 30:
            text += "**คำเตือน:** RSI อยู่ในระดับ Oversold - อาจมีการปรับตัวขึ้น\n"
        
        if self.market_indicators:
            text += "\n**ใช้ข้อมูลราคาจริงจาก dataset ในการวิเคราะห์**\n"
        
        text += "\n**คำแนะนำ:** ใช้ TP/SL ตามที่ระบุ และจัดการความเสี่ยงอย่างเหมาะสม"
        text += "\n**หมายเหตุ:** XAUUSD มี volatility สูง ควรใช้ Stop Loss อย่างเคร่งครัด"
        
        return text
    
    def combine_analysis_results(self, results):
        """รวมผลลัพธ์จากการวิเคราะห์หลายรูป"""
        if not results:
            return {
                'direction': None,
                'tp1': None,
                'tp2': None,
                'tp3': None,
                'sl': None,
                'confidence': 0,
                'analysis': '**ไม่สามารถวิเคราะห์ได้**\n\nไม่พบกราฟที่สามารถวิเคราะห์ได้'
            }
        
        # นับทิศทาง
        up_count = sum(1 for r in results if r.get('direction') == 'UP')
        down_count = sum(1 for r in results if r.get('direction') == 'DOWN')
        
        # กำหนดทิศทางจากเสียงส่วนใหญ่
        if up_count > down_count:
            direction = 'UP'
        elif down_count > up_count:
            direction = 'DOWN'
        else:
            direction = results[0].get('direction', 'UP')
        
        # คำนวณค่าเฉลี่ยของ TP/SL และ confidence
        valid_results = [r for r in results if r.get('tp1') is not None]
        
        if valid_results:
            avg_tp1 = sum(r.get('tp1', 0) for r in valid_results) / len(valid_results)
            avg_tp2 = sum(r.get('tp2', 0) for r in valid_results) / len(valid_results)
            avg_tp3 = sum(r.get('tp3', 0) for r in valid_results) / len(valid_results)
            avg_sl = sum(r.get('sl', 0) for r in valid_results) / len(valid_results)
            avg_confidence = sum(r.get('confidence', 0) for r in valid_results) / len(valid_results)
            
            # สร้างข้อความวิเคราะห์
            analysis = f"**ผลการวิเคราะห์กราฟ XAUUSD (รวม {len(results)} รูป)**\n\n"
            analysis += f"**ทิศทาง:** {'ขึ้น' if direction == 'UP' else 'ลง'} ({direction})\n"
            analysis += f"**ความมั่นใจ:** {avg_confidence:.1f}%\n\n"
            analysis += f"**ผลการวิเคราะห์:**\n"
            analysis += f"- วิเคราะห์จาก {len(results)} รูปกราฟ\n"
            analysis += f"- ทิศทางขึ้น: {up_count} รูป\n"
            analysis += f"- ทิศทางลง: {down_count} รูป\n\n"
            analysis += "**คำแนะนำ:** ใช้ TP/SL ตามที่ระบุ และจัดการความเสี่ยงอย่างเหมาะสม"
            
            return {
                'direction': direction,
                'tp1': round(avg_tp1, 2),
                'tp2': round(avg_tp2, 2),
                'tp3': round(avg_tp3, 2),
                'sl': round(avg_sl, 2),
                'confidence': round(avg_confidence),
                'analysis': analysis
            }
        else:
            return results[0] if results else {
                'direction': None,
                'tp1': None,
                'tp2': None,
                'tp3': None,
                'sl': None,
                'confidence': 0,
                'analysis': '**ไม่สามารถวิเคราะห์ได้**'
            }
    
    def get_fallback_analysis(self):
        """ส่งคืนผลลัพธ์ตัวอย่างเมื่อเกิดข้อผิดพลาด (XAUUSD)"""
        return {
            'direction': 'UP',
            'tp1': 2650.00,
            'tp2': 2660.00,
            'tp3': 2670.00,
            'sl': 2630.00,
            'confidence': 65,
            'analysis': '**ผลการวิเคราะห์กราฟ XAUUSD (ทองคำ)**\n\nเกิดข้อผิดพลาดในการอ่านกราฟ กรุณาลองส่งรูปใหม่ที่ชัดเจนกว่านี้\n\n**หมายเหตุ:** ผลลัพธ์นี้เป็นตัวอย่างเท่านั้น'
        }

