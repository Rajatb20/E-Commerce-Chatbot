"""
Database Module for Chat Persistence and Analytics

Provides SQLite-based storage for chat history, user sessions, and analytics data.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from contextlib import contextmanager
import threading

from logger import get_logger


@dataclass
class ChatMessage:
    """Represents a chat message."""
    id: Optional[int]
    session_id: str
    role: str  # 'user', 'assistant', 'system'
    content: str
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class Session:
    """Represents a user session."""
    id: str
    created_at: datetime
    last_activity: datetime
    user_agent: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class AnalyticsEvent:
    """Represents an analytics event."""
    id: Optional[int]
    session_id: str
    event_type: str
    event_data: Dict[str, Any]
    timestamp: datetime


class Database:
    """SQLite database manager for chat persistence and analytics."""
    
    _local = threading.local()
    
    def __init__(self, db_path: str = "chat_history.db"):
        self.db_path = Path(db_path)
        self.logger = get_logger("database")
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local connection."""
        if not hasattr(self._local, "connection") or self._local.connection is None:
            self._local.connection = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES
            )
            self._local.connection.row_factory = sqlite3.Row
        return self._local.connection
    
    @contextmanager
    def transaction(self):
        """Context manager for database transactions."""
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            self.logger.error(f"Transaction failed: {e}")
            raise
    
    def _init_database(self) -> None:
        """Initialize database schema."""
        with self.transaction() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TIMESTAMP NOT NULL,
                    last_activity TIMESTAMP NOT NULL,
                    user_agent TEXT,
                    metadata TEXT
                );
                
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
                
                CREATE TABLE IF NOT EXISTS analytics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_data TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
                
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
                CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp);
                CREATE INDEX IF NOT EXISTS idx_analytics_session ON analytics(session_id);
                CREATE INDEX IF NOT EXISTS idx_analytics_type ON analytics(event_type);
            """)
        self.logger.info(f"Database initialized: {self.db_path}")
    
    # Session Management
    def create_session(self, session_id: str, user_agent: Optional[str] = None) -> Session:
        """Create a new session."""
        now = datetime.now()
        session = Session(
            id=session_id,
            created_at=now,
            last_activity=now,
            user_agent=user_agent
        )
        
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sessions (id, created_at, last_activity, user_agent) VALUES (?, ?, ?, ?)",
                (session.id, session.created_at, session.last_activity, session.user_agent)
            )
        
        self.logger.debug(f"Created session: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """Get session by ID."""
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?",
            (session_id,)
        ).fetchone()
        
        if row:
            return Session(
                id=row["id"],
                created_at=row["created_at"],
                last_activity=row["last_activity"],
                user_agent=row["user_agent"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else None
            )
        return None
    
    def update_session_activity(self, session_id: str) -> None:
        """Update session last activity timestamp."""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE sessions SET last_activity = ? WHERE id = ?",
                (datetime.now(), session_id)
            )
    
    # Message Management
    def save_message(self, message: ChatMessage) -> int:
        """Save a chat message."""
        with self.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO messages (session_id, role, content, timestamp, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    message.session_id,
                    message.role,
                    message.content,
                    message.timestamp,
                    json.dumps(message.metadata) if message.metadata else None
                )
            )
            message_id = cursor.lastrowid
        
        self.logger.debug(f"Saved message {message_id} for session {message.session_id}")
        return message_id
    
    def get_session_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        include_system: bool = False
    ) -> List[ChatMessage]:
        """Get messages for a session."""
        conn = self._get_connection()
        
        query = "SELECT * FROM messages WHERE session_id = ?"
        params = [session_id]
        
        if not include_system:
            query += " AND role != 'system'"
        
        query += " ORDER BY timestamp ASC"
        
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        
        rows = conn.execute(query, params).fetchall()
        
        return [
            ChatMessage(
                id=row["id"],
                session_id=row["session_id"],
                role=row["role"],
                content=row["content"],
                timestamp=row["timestamp"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else None
            )
            for row in rows
        ]
    
    def delete_session_messages(self, session_id: str) -> int:
        """Delete all messages for a session."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,)
            )
            return cursor.rowcount
    
    # Analytics
    def log_event(
        self,
        session_id: str,
        event_type: str,
        event_data: Optional[Dict[str, Any]] = None
    ) -> int:
        """Log an analytics event."""
        event = AnalyticsEvent(
            id=None,
            session_id=session_id,
            event_type=event_type,
            event_data=event_data or {},
            timestamp=datetime.now()
        )
        
        with self.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO analytics (session_id, event_type, event_data, timestamp)
                   VALUES (?, ?, ?, ?)""",
                (event.session_id, event.event_type, json.dumps(event.event_data), event.timestamp)
            )
            return cursor.lastrowid
    
    def get_analytics_summary(self, days: int = 7) -> Dict[str, Any]:
        """Get analytics summary for the specified period."""
        conn = self._get_connection()
        
        # Total sessions
        total_sessions = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE created_at >= datetime('now', ?)",
            (f"-{days} days",)
        ).fetchone()[0]
        
        # Total messages
        total_messages = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE timestamp >= datetime('now', ?)",
            (f"-{days} days",)
        ).fetchone()[0]
        
        # Events by type
        events = conn.execute(
            """SELECT event_type, COUNT(*) as count 
               FROM analytics 
               WHERE timestamp >= datetime('now', ?)
               GROUP BY event_type""",
            (f"-{days} days",)
        ).fetchall()
        
        return {
            "period_days": days,
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "events_by_type": {row["event_type"]: row["count"] for row in events}
        }
    
    def export_session_history(self, session_id: str) -> Dict[str, Any]:
        """Export complete session history as JSON-serializable dict."""
        session = self.get_session(session_id)
        messages = self.get_session_messages(session_id, include_system=True)
        
        return {
            "session": {
                "id": session.id,
                "created_at": session.created_at.isoformat(),
                "last_activity": session.last_activity.isoformat()
            } if session else None,
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat()
                }
                for msg in messages
            ]
        }


# Global database instance
_db: Optional[Database] = None


def get_database(db_path: str = "chat_history.db") -> Database:
    """Get or create the global database instance."""
    global _db
    if _db is None:
        _db = Database(db_path)
    return _db
