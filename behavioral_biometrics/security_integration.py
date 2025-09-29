import json
import logging
import time
from typing import Dict, List, Optional, Callable
from datetime import datetime
import sqlite3
import threading
import queue
import os
from pathlib import Path


class SecurityIntegration:
    """
    Integrates behavioral biometrics with external security systems.
    Handles alerts, logging, and security policy enforcement.
    """

    def __init__(self, config_path: str = "config/settings.json"):
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()

        # Security integrations
        self.webhook_url = self.config.get('webhook_url')
        self.email_config = self.config.get('email_alerts', {})
        self.database_path = self.config.get('database_path', 'security_logs.db')
        self.siem_integration = self.config.get('siem_integration', {})

        # Alert queues for async processing
        self.alert_queue = queue.Queue()
        self.log_queue = queue.Queue(maxsize=1000)

        # Start background processors
        self.alert_processor = threading.Thread(target=self._process_alerts, daemon=True)
        self.log_processor = threading.Thread(target=self._process_logs, daemon=True)

        self.alert_processor.start()
        self.log_processor.start()

        # Initialize database
        self._init_database()

        # Alert templates
        self.alert_templates = {
            'auth_failure': "Authentication failed for user {user_id}. Score: {score:.3f}",
            'risk_detected': "High risk behavior detected for user {user_id}. Risk score: {risk_score:.3f}",
            'session_timeout': "Session timed out for user {user_id} due to inactivity",
            'anomaly_detected': "Behavioral anomaly detected for user {user_id}. Details: {details}",
            'profile_created': "New behavioral profile created for user {user_id}"
        }

    def _load_config(self, config_path: str) -> Dict:
        """Load security configuration"""
        default_config = {
            'webhook_url': None,
            'email_alerts': {'enabled': False},
            'database_path': 'security_logs.db',
            'siem_integration': {'enabled': False},
            'alert_levels': {
                'critical': ['webhook'],
                'high': ['webhook'],
                'medium': ['webhook'],
                'low': ['log_only']
            },
            'log_retention_days': 30,
            'enable_real_time_alerts': True
        }

        try:
            with open(config_path, 'r') as f:
                loaded_config = json.load(f)
                # Merge with defaults
                default_config.update(loaded_config)
                return default_config
        except FileNotFoundError:
            return default_config

    def _init_database(self):
        """Initialize SQLite database for security logs"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS security_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL,
                    user_id TEXT,
                    event_type TEXT,
                    severity TEXT,
                    details TEXT,
                    source_ip TEXT,
                    session_id TEXT,
                    created_at REAL
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    session_start REAL,
                    session_end REAL,
                    auth_events INTEGER,
                    risk_events INTEGER,
                    anomaly_events INTEGER,
                    final_status TEXT
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS behavioral_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    profile_data TEXT,
                    created_at REAL,
                    updated_at REAL,
                    profile_strength REAL
                )
            ''')

            conn.commit()
            conn.close()

            self.logger.info(f"Database initialized at {self.database_path}")

        except Exception as e:
            self.logger.error(f"Database initialization error: {e}")

    def _process_alerts(self):
        """Background thread to process alerts"""
        while True:
            try:
                # For now, just keep the thread alive
                # In a real implementation, this would process alerts from a queue
                time.sleep(1)
            except Exception as e:
                self.logger.error(f"Alert processing error: {e}")

    def _setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger("SecurityIntegration")

    def log_security_event(self, user_id: str, event_type: str, severity: str,
                          details: Dict, source_ip: str = None, session_id: str = None):
        """
        Log a security event to the database and external systems

        Args:
            user_id: User identifier
            event_type: Type of security event
            severity: Severity level (critical, high, medium, low)
            details: Event details dictionary
            source_ip: Source IP address
            session_id: Session identifier
        """
        # Add to log queue for async processing
        log_entry = {
            'timestamp': time.time(),
            'user_id': user_id,
            'event_type': event_type,
            'severity': severity,
            'details': json.dumps(details),
            'source_ip': source_ip,
            'session_id': session_id
        }

        try:
            self.log_queue.put_nowait(log_entry)
        except queue.Full:
            self.logger.warning("Log queue full, dropping log entry")

        # Real-time alert if enabled and severity is high enough
        if self.config['enable_real_time_alerts']:
            alert_methods = self.config['alert_levels'].get(severity, ['log_only'])
            if 'webhook' in alert_methods or 'email' in alert_methods or 'siem' in alert_methods:
                self._send_alert(user_id, event_type, severity, details)

    def _process_logs(self):
        """Background thread to process log entries"""
        while True:
            try:
                log_entry = self.log_queue.get(timeout=1)
                self._write_to_database(log_entry)
                self.log_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Log processing error: {e}")

    def _write_to_database(self, log_entry: Dict):
        """Write log entry to database"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO security_events
                (timestamp, user_id, event_type, severity, details, source_ip, session_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                log_entry['timestamp'],
                log_entry['user_id'],
                log_entry['event_type'],
                log_entry['severity'],
                log_entry['details'],
                log_entry['source_ip'],
                log_entry['session_id'],
                time.time()
            ))

            conn.commit()
            conn.close()

        except Exception as e:
            self.logger.error(f"Database write error: {e}")

    def _send_alert(self, user_id: str, event_type: str, severity: str, details: Dict):
        """Send alert through configured channels"""
        alert_text = self._format_alert(user_id, event_type, severity, details)

        # Send to webhook
        if self.webhook_url and 'webhook' in self.config['alert_levels'].get(severity, []):
            self._send_webhook_alert(alert_text, severity, details)

        # Send email alert
        if self.email_config.get('enabled') and 'email' in self.config['alert_levels'].get(severity, []):
            self._send_email_alert(user_id, event_type, severity, alert_text)

        # Send to SIEM
        if self.siem_integration.get('enabled') and 'siem' in self.config['alert_levels'].get(severity, []):
            self._send_siem_alert(user_id, event_type, severity, details)

    def _format_alert(self, user_id: str, event_type: str, severity: str, details: Dict) -> str:
        """Format alert message"""
        template = self.alert_templates.get(event_type, "Security event: {event_type} for user {user_id}")

        try:
            return template.format(user_id=user_id, event_type=event_type, severity=severity, **details)
        except:
            return f"Security alert for user {user_id}: {event_type} (severity: {severity})"

    def _send_webhook_alert(self, message: str, severity: str, details: Dict):
        """Send alert to webhook endpoint"""
        if not self.webhook_url or not REQUESTS_AVAILABLE:
            return

        try:
            payload = {
                'timestamp': time.time(),
                'message': message,
                'severity': severity,
                'details': details
            }

            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=5,
                headers={'Content-Type': 'application/json'}
            )

            if response.status_code == 200:
                self.logger.info("Webhook alert sent successfully")
            else:
                self.logger.error(f"Webhook alert failed: {response.status_code}")

        except Exception as e:
            self.logger.error(f"Webhook alert error: {e}")

    def _send_email_alert(self, user_id: str, event_type: str, severity: str, message: str):
        """Send email alert"""
        if not EMAIL_AVAILABLE or not self.email_config.get('enabled'):
            return

        try:
            msg = MimeMultipart()
            msg['From'] = self.email_config['from_email']
            msg['To'] = ', '.join(self.email_config['to_emails'])
            msg['Subject'] = f"Security Alert: {severity.upper()} - {event_type}"

            # Email body
            body = f"""
Security Alert

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
User ID: {user_id}
Event Type: {event_type}
Severity: {severity.upper()}

Message: {message}

This is an automated security alert. Please review the situation.
            """

            msg.attach(MimeText(body, 'plain'))

            # Send email
            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['username'], self.email_config['password'])
            server.send_message(msg)
            server.quit()

            self.logger.info(f"Email alert sent for user {user_id}")

        except Exception as e:
            self.logger.error(f"Email alert error: {e}")

    def _send_siem_alert(self, user_id: str, event_type: str, severity: str, details: Dict):
        """Send alert to SIEM system"""
        if not REQUESTS_AVAILABLE or not self.siem_integration.get('enabled'):
            return

        try:
            siem_payload = {
                'timestamp': int(time.time()),
                'user_id': user_id,
                'event_type': event_type,
                'severity': severity,
                'details': details,
                'source': 'behavioral_biometrics',
                'category': 'authentication'
            }

            headers = {
                'Authorization': f"Bearer {self.siem_integration['api_key']}",
                'Content-Type': 'application/json'
            }

            response = requests.post(
                self.siem_integration['endpoint'],
                json=siem_payload,
                headers=headers,
                timeout=5
            )

            if response.status_code == 200:
                self.logger.info("SIEM alert sent successfully")
            else:
                self.logger.error(f"SIEM alert failed: {response.status_code}")

        except Exception as e:
            self.logger.error(f"SIEM alert error: {e}")

    def register_session(self, user_id: str, session_start: float, session_id: str):
        """Register a new user session"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO user_sessions
                (user_id, session_start, session_id)
                VALUES (?, ?, ?)
            ''', (user_id, session_start, session_id))

            conn.commit()
            conn.close()

            self.logger.info(f"Session registered for user {user_id}")

        except Exception as e:
            self.logger.error(f"Session registration error: {e}")

    def update_session(self, user_id: str, session_id: str, session_end: float = None,
                      auth_events: int = 0, risk_events: int = 0, anomaly_events: int = 0,
                      final_status: str = 'active'):
        """Update session information"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            if session_end:
                cursor.execute('''
                    UPDATE user_sessions
                    SET session_end = ?, auth_events = ?, risk_events = ?, anomaly_events = ?, final_status = ?
                    WHERE user_id = ? AND session_id = ?
                ''', (session_end, auth_events, risk_events, anomaly_events, final_status, user_id, session_id))
            else:
                cursor.execute('''
                    UPDATE user_sessions
                    SET auth_events = ?, risk_events = ?, anomaly_events = ?
                    WHERE user_id = ? AND session_id = ?
                ''', (auth_events, risk_events, anomaly_events, user_id, session_id))

            conn.commit()
            conn.close()

        except Exception as e:
            self.logger.error(f"Session update error: {e}")

    def get_user_security_history(self, user_id: str, days: int = 7) -> List[Dict]:
        """Get security history for a user"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cutoff_time = time.time() - (days * 24 * 3600)

            cursor.execute('''
                SELECT timestamp, event_type, severity, details
                FROM security_events
                WHERE user_id = ? AND timestamp > ?
                ORDER BY timestamp DESC
            ''', (user_id, cutoff_time))

            rows = cursor.fetchall()
            conn.close()

            return [
                {
                    'timestamp': row[0],
                    'event_type': row[1],
                    'severity': row[2],
                    'details': json.loads(row[3]) if row[3] else {}
                }
                for row in rows
            ]

        except Exception as e:
            self.logger.error(f"Error fetching security history: {e}")
            return []

    def cleanup_old_logs(self):
        """Clean up old log entries based on retention policy"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cutoff_time = time.time() - (self.config['log_retention_days'] * 24 * 3600)

            cursor.execute('DELETE FROM security_events WHERE timestamp < ?', (cutoff_time,))
            conn.commit()
            conn.close()

            self.logger.info(f"Cleaned up logs older than {self.config['log_retention_days']} days")

        except Exception as e:
            self.logger.error(f"Log cleanup error: {e}")

    def get_system_stats(self) -> Dict:
        """Get system-wide security statistics"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            # Get event counts by severity
            cursor.execute('''
                SELECT severity, COUNT(*) as count
                FROM security_events
                WHERE timestamp > ?
                GROUP BY severity
            ''', (time.time() - 24 * 3600,))  # Last 24 hours

            severity_counts = dict(cursor.fetchall())

            # Get total sessions
            cursor.execute('SELECT COUNT(*) FROM user_sessions WHERE session_start > ?',
                         (time.time() - 24 * 3600,))
            active_sessions = cursor.fetchone()[0]

            conn.close()

            return {
                'severity_counts': severity_counts,
                'active_sessions': active_sessions,
                'total_events_24h': sum(severity_counts.values())
            }

        except Exception as e:
            self.logger.error(f"Error getting system stats: {e}")
            return {}


# Example usage
if __name__ == "__main__":
    # Create security integration
    security = SecurityIntegration()

    # Log a test event
    security.log_security_event(
        user_id="test_user",
        event_type="auth_failure",
        severity="high",
        details={"score": 0.3, "reason": "Low confidence"},
        session_id="session_123"
    )

    # Get user history
    history = security.get_user_security_history("test_user")
    print("Security History:", history)

    # Get system stats
    stats = security.get_system_stats()
    print("System Stats:", stats)
