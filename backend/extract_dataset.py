"""
Script สำหรับ extract และโหลด dataset จาก archive.zip
"""
import zipfile
import os
import pandas as pd
import json
import sys
from datetime import datetime

# Fix Unicode encoding for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

def extract_archive(archive_path=None, extract_to='datasets/extracted'):
    """Extract archive.zip ไปยัง datasets/extracted"""
    # หา archive.zip ใน root directory หรือ backend directory
    if archive_path is None:
        # ลองหาในหลาย path
        possible_paths = [
            'archive.zip',
            '../archive.zip',
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'archive.zip')
        ]
        for path in possible_paths:
            if os.path.exists(path):
                archive_path = path
                break
        
        if archive_path is None:
            print("[ERROR] Archive file not found. Please specify the path to archive.zip")
            return False
    
    print(f"[INFO] Extracting {archive_path}...")
    
    if not os.path.exists(archive_path):
        print(f"[ERROR] Archive file not found: {archive_path}")
        return False
    
    os.makedirs(extract_to, exist_ok=True)
    
    try:
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"[OK] Extracted to {extract_to}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to extract: {e}")
        return False

def analyze_dataset_structure(extract_path='datasets/extracted'):
    """วิเคราะห์โครงสร้างของ dataset"""
    print(f"\n[INFO] Analyzing dataset structure in {extract_path}...")
    
    if not os.path.exists(extract_path):
        print(f"[ERROR] Extract path not found: {extract_path}")
        return None
    
    structure = {
        'csv_files': [],
        'json_files': [],
        'txt_files': [],
        'other_files': [],
        'directories': []
    }
    
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            filepath = os.path.join(root, file)
            rel_path = os.path.relpath(filepath, extract_path)
            
            if file.endswith('.csv'):
                structure['csv_files'].append(rel_path)
            elif file.endswith('.json'):
                structure['json_files'].append(rel_path)
            elif file.endswith('.txt'):
                structure['txt_files'].append(rel_path)
            else:
                structure['other_files'].append(rel_path)
        
        for dir_name in dirs:
            dir_path = os.path.join(root, dir_name)
            rel_path = os.path.relpath(dir_path, extract_path)
            structure['directories'].append(rel_path)
    
    print(f"\n[INFO] Found:")
    print(f"  CSV files: {len(structure['csv_files'])}")
    print(f"  JSON files: {len(structure['json_files'])}")
    print(f"  TXT files: {len(structure['txt_files'])}")
    print(f"  Other files: {len(structure['other_files'])}")
    print(f"  Directories: {len(structure['directories'])}")
    
    if structure['csv_files']:
        print(f"\n[INFO] Sample CSV files:")
        for f in structure['csv_files'][:10]:
            print(f"  - {f}")
    
    return structure

def load_csv_dataset(csv_path, symbol_name=None):
    """โหลด CSV file และแปลงเป็น DataFrame"""
    try:
        # ลองอ่าน CSV ด้วยหลายวิธี
        df = None
        
        # Method 1: CSV with semicolon separator (ตรวจสอบก่อน)
        try:
            # อ่านแถวแรกเพื่อตรวจสอบ separator
            with open(csv_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()
                if ';' in first_line:
                    df = pd.read_csv(csv_path, sep=';', encoding='utf-8')
                else:
                    df = pd.read_csv(csv_path, encoding='utf-8')
        except:
            pass
        
        # Method 2: CSV with different separators
        if df is None or df.empty:
            try:
                df = pd.read_csv(csv_path, sep=';', encoding='utf-8')
            except:
                pass
        
        # Method 3: CSV with encoding issues
        if df is None or df.empty:
            try:
                df = pd.read_csv(csv_path, sep=';', encoding='latin-1')
            except:
                pass
        
        # Method 4: Standard CSV
        if df is None or df.empty:
            try:
                df = pd.read_csv(csv_path)
            except:
                pass
        
        if df is None or df.empty:
            print(f"[WARNING] Could not read {csv_path}")
            return None
        
        # ตรวจสอบ columns ที่จำเป็น (OHLC)
        required_cols = ['Open', 'High', 'Low', 'Close']
        date_cols = ['Date', 'datetime', 'timestamp', 'time']
        
        # หา date column
        date_col = None
        for col in date_cols:
            if col in df.columns:
                date_col = col
                break
        
        # ถ้าไม่มี date column ให้ใช้ index
        if date_col:
            # รองรับ date format หลายแบบ เช่น '2004.06.11 07:00'
            df[date_col] = pd.to_datetime(df[date_col], format='mixed', errors='coerce')
            df.set_index(date_col, inplace=True)
        
        # ตรวจสอบว่ามี OHLC columns หรือไม่
        has_ohlc = all(col in df.columns for col in required_cols)
        
        if not has_ohlc:
            # ลองหา columns ที่คล้ายกัน
            col_lower = {col.lower(): col for col in df.columns}
            if 'open' in col_lower and 'high' in col_lower and 'low' in col_lower and 'close' in col_lower:
                df.rename(columns={
                    col_lower['open']: 'Open',
                    col_lower['high']: 'High',
                    col_lower['low']: 'Low',
                    col_lower['close']: 'Close'
                }, inplace=True)
                has_ohlc = True
        
        if has_ohlc:
            # แปลง OHLC columns เป็น numeric
            for col in required_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # ลบ rows ที่มี NaN ใน OHLC
            df = df.dropna(subset=required_cols)
            
            if not df.empty:
                print(f"[OK] Loaded {csv_path}: {len(df)} records")
                return df
            else:
                print(f"[WARNING] {csv_path} has no valid data after cleaning")
                return None
        else:
            print(f"[WARNING] {csv_path} does not have OHLC columns")
            print(f"  Available columns: {list(df.columns)}")
            return None
            
    except Exception as e:
        print(f"[ERROR] Error loading {csv_path}: {e}")
        return None

def process_extracted_dataset(extract_path='datasets/extracted', output_path='datasets/market_data.json'):
    """ประมวลผล dataset ที่ extract แล้วและบันทึกเป็น market_data.json"""
    print(f"\n[INFO] Processing extracted dataset...")
    
    structure = analyze_dataset_structure(extract_path)
    if not structure:
        return None
    
    market_data = {
        'forex': {},
        'crypto': {},
        'indices': {},
        'loaded_at': datetime.now().isoformat(),
        'source': 'archive.zip'
    }
    
    # โหลด CSV files
    csv_count = 0
    for csv_file in structure['csv_files']:
        csv_path = os.path.join(extract_path, csv_file)
        df = load_csv_dataset(csv_path)
        
        if df is not None and not df.empty:
            # กำหนด symbol name จาก filename
            symbol_name = os.path.splitext(os.path.basename(csv_file))[0]
            
            # ตรวจสอบว่าเป็น XAUUSD/Gold หรือไม่ (รองรับ XAU, XAUUSD, GOLD, GC)
            symbol_upper = symbol_name.upper()
            if any(keyword in symbol_upper for keyword in ['XAU', 'XAUUSD', 'GOLD', 'GC']):
                # ใช้ชื่อที่สั้นกว่าและชัดเจน
                display_name = 'XAUUSD' if 'XAU' in symbol_upper else symbol_name
                market_data['forex'][display_name] = {
                    'data': df.to_dict('records'),
                    'last_update': datetime.now().isoformat(),
                    'source_file': csv_file,
                    'original_name': symbol_name
                }
                csv_count += 1
            else:
                # เก็บไว้ใน other category
                if 'other' not in market_data:
                    market_data['other'] = {}
                market_data['other'][symbol_name] = {
                    'data': df.to_dict('records'),
                    'last_update': datetime.now().isoformat(),
                    'source_file': csv_file
                }
    
    # บันทึกเป็น JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(market_data, f, indent=2, default=str)
    
    print(f"\n[OK] Processed {csv_count} CSV files")
    print(f"[OK] Saved to {output_path}")
    
    return market_data

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract and process dataset from archive.zip')
    parser.add_argument('--archive', type=str, help='Path to archive.zip file')
    parser.add_argument('--extract-to', type=str, default='datasets/extracted', help='Extraction directory')
    parser.add_argument('--output', type=str, default='datasets/market_data.json', help='Output JSON file')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Dataset Extraction and Processing Tool")
    print("=" * 60)
    
    # Step 1: Extract archive
    if extract_archive(args.archive, args.extract_to):
        # Step 2: Analyze structure
        structure = analyze_dataset_structure(args.extract_to)
        
        # Step 3: Process dataset
        if structure:
            market_data = process_extracted_dataset(args.extract_to, args.output)
            if market_data:
                print("\n[OK] Dataset processing completed!")
                print(f"[INFO] Total symbols loaded: {len(market_data.get('forex', {}))}")
            else:
                print("\n[ERROR] Failed to process dataset")
        else:
            print("\n[ERROR] Could not analyze dataset structure")
    else:
        print("\n[ERROR] Failed to extract archive")

