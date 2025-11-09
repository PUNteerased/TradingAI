"""
ระบบเก็บประวัติการสนทนา (Chat History)
"""
import json
import os
from datetime import datetime
from typing import List, Dict

class ChatHistoryManager:
    def __init__(self, storage_dir='chat_history'):
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
    
    def save_conversation(self, session_id: str, messages: List[Dict]):
        """บันทึกการสนทนา"""
        try:
            filepath = os.path.join(self.storage_dir, f"{session_id}.json")
            
            conversation = {
                'session_id': session_id,
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat(),
                'message_count': len(messages),
                'messages': messages
            }
            
            # ถ้ามีไฟล์เดิม ให้โหลดและอัปเดต
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    existing = json.load(f)
                    conversation['created_at'] = existing.get('created_at', conversation['created_at'])
                    conversation['updated_at'] = datetime.now().isoformat()
                    conversation['messages'] = existing.get('messages', []) + messages
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(conversation, f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            print(f"Error saving conversation: {e}")
            return False
    
    def load_conversation(self, session_id: str) -> Dict:
        """โหลดการสนทนา"""
        try:
            filepath = os.path.join(self.storage_dir, f"{session_id}.json")
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            print(f"Error loading conversation: {e}")
            return None
    
    def get_all_sessions(self) -> List[Dict]:
        """ดึงรายการ session ทั้งหมด"""
        sessions = []
        try:
            for filename in os.listdir(self.storage_dir):
                if filename.endswith('.json'):
                    session_id = filename[:-5]
                    session_data = self.load_conversation(session_id)
                    if session_data:
                        sessions.append({
                            'session_id': session_id,
                            'created_at': session_data.get('created_at'),
                            'updated_at': session_data.get('updated_at'),
                            'message_count': session_data.get('message_count', 0)
                        })
        except Exception as e:
            print(f"Error getting sessions: {e}")
        
        return sorted(sessions, key=lambda x: x.get('updated_at', ''), reverse=True)
    
    def delete_conversation(self, session_id: str) -> bool:
        """ลบการสนทนา"""
        try:
            filepath = os.path.join(self.storage_dir, f"{session_id}.json")
            if os.path.exists(filepath):
                os.remove(filepath)
                return True
            return False
        except Exception as e:
            print(f"Error deleting conversation: {e}")
            return False

