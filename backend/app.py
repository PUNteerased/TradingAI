from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
from chart_analyzer import ChartAnalyzer
from chat_history import ChatHistoryManager
import json
import uuid
from datetime import datetime

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize the chart analyzer
analyzer = ChartAnalyzer()

# Initialize chat history manager
chat_history = ChatHistoryManager()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/analyze', methods=['POST'])
def analyze_chart():
    try:
        # ดึง session_id หรือสร้างใหม่
        session_id = request.form.get('session_id') or request.headers.get('X-Session-ID') or str(uuid.uuid4())
        
        # รองรับทั้ง 'image' (single) และ 'images' (multiple)
        files = []
        if 'images' in request.files:
            files = request.files.getlist('images')
        elif 'image' in request.files:
            files = [request.files['image']]
        
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'ไม่มีรูปภาพ'}), 400
        
        message = request.form.get('message', '')
        
        # บันทึก user message
        user_message = {
            'role': 'user',
            'content': message,
            'timestamp': datetime.now().isoformat(),
            'image_count': len([f for f in files if f.filename])
        }
        
        # บันทึกไฟล์ทั้งหมด
        filepaths = []
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
                filepaths.append(filepath)
        
        if not filepaths:
            return jsonify({'error': 'รูปแบบไฟล์ไม่รองรับ'}), 400
        
        # วิเคราะห์กราฟ (ใช้รูปแรกหรือรวมผลลัพธ์จากหลายรูป)
        if len(filepaths) == 1:
            result = analyzer.analyze_chart(filepaths[0])
        else:
            # วิเคราะห์หลายรูปและรวมผลลัพธ์
            results = []
            for filepath in filepaths:
                res = analyzer.analyze_chart(filepath)
                if res.get('direction') is not None:
                    results.append(res)
            
            if not results:
                result = {
                    'direction': None,
                    'tp1': None,
                    'tp2': None,
                    'tp3': None,
                    'sl': None,
                    'confidence': 0,
                    'analysis': '**ไม่สามารถวิเคราะห์ได้**\n\nไม่พบกราฟที่สามารถวิเคราะห์ได้จากรูปที่ส่งมา\n\nกรุณาส่งรูปกราฟ XAUUSD จาก MT5 ที่ชัดเจน'
                }
            else:
                # รวมผลลัพธ์จากหลายรูป
                result = analyzer.combine_analysis_results(results)
        
        # Clean up uploaded files
        for filepath in filepaths:
            try:
                os.remove(filepath)
            except:
                pass
        
        # บันทึก assistant response
        assistant_message = {
            'role': 'assistant',
            'content': result.get('analysis', ''),
            'timestamp': datetime.now().isoformat(),
            'direction': result.get('direction'),
            'tp1': result.get('tp1'),
            'tp2': result.get('tp2'),
            'tp3': result.get('tp3'),
            'sl': result.get('sl'),
            'confidence': result.get('confidence', 0)
        }
        
        # บันทึกการสนทนา
        chat_history.save_conversation(session_id, [user_message, assistant_message])
        
        # Format response to match frontend expectations
        response = {
            'session_id': session_id,
            'analysis': result.get('analysis', ''),
            'direction': result.get('direction'),
            'tp1': result.get('tp1'),
            'tp2': result.get('tp2'),
            'tp3': result.get('tp3'),
            'sl': result.get('sl'),
            'confidence': result.get('confidence', 0)
        }
        
        return jsonify(response)
            
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': f'เกิดข้อผิดพลาด: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'Trading AI API is running'})

@app.route('/api/chat/history/<session_id>', methods=['GET'])
def get_chat_history(session_id):
    """ดึงประวัติการสนทนา"""
    try:
        conversation = chat_history.load_conversation(session_id)
        if conversation:
            return jsonify(conversation)
        return jsonify({'error': 'ไม่พบการสนทนา'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/sessions', methods=['GET'])
def get_all_sessions():
    """ดึงรายการ session ทั้งหมด"""
    try:
        sessions = chat_history.get_all_sessions()
        return jsonify({'sessions': sessions, 'count': len(sessions)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/history/<session_id>', methods=['DELETE'])
def delete_chat_history(session_id):
    """ลบประวัติการสนทนา"""
    try:
        success = chat_history.delete_conversation(session_id)
        if success:
            return jsonify({'message': 'ลบการสนทนาเรียบร้อย'})
        return jsonify({'error': 'ไม่พบการสนทนา'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    import sys
    # Fix Unicode encoding for Windows console
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass
    
    print("[INFO] Starting Trading AI Server...")
    print("[INFO] Chart Analyzer initialized")
    app.run(debug=True, port=5000, host='0.0.0.0')

