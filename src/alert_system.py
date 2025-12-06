"""
Real-time Alert System for Market Events and Trading Signals
Provides intelligent notifications for price movements, news events, and trading opportunities
"""

import smtplib
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import logging
import threading
import time
import queue
from typing import Dict, List, Optional, Callable
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AlertRule:
    """Represents an alert rule with conditions and actions"""

    def __init__(self, rule_id: str, name: str, conditions: Dict, actions: List[str],
                 severity: str = 'medium', enabled: bool = True):
        self.rule_id = rule_id
        self.name = name
        self.conditions = conditions
        self.actions = actions
        self.severity = severity
        self.enabled = enabled
        self.last_triggered = None
        self.trigger_count = 0

    def check_condition(self, data: Dict) -> bool:
        """Check if alert conditions are met"""
        if not self.enabled:
            return False

        for condition_key, condition_value in self.conditions.items():
            if condition_key not in data:
                return False

            data_value = data[condition_key]

            if isinstance(condition_value, dict):
                # Complex condition with operator
                operator = condition_value.get('operator', '>')
                threshold = condition_value.get('value')

                if operator == '>':
                    if not (data_value > threshold):
                        return False
                elif operator == '<':
                    if not (data_value < threshold):
                        return False
                elif operator == '>=':
                    if not (data_value >= threshold):
                        return False
                elif operator == '<=':
                    if not (data_value <= threshold):
                        return False
                elif operator == '==':
                    if not (data_value == threshold):
                        return False
                elif operator == 'change_percent':
                    # Special case for percentage change
                    if 'previous_value' in data:
                        change = ((data_value - data['previous_value']) / data['previous_value']) * 100
                        if abs(change) < threshold:
                            return False
            else:
                # Simple threshold check
                if not (data_value > condition_value):
                    return False

        return True

    def trigger(self, data: Dict):
        """Trigger the alert"""
        self.last_triggered = datetime.now()
        self.trigger_count += 1

        alert_data = {
            'rule_id': self.rule_id,
            'rule_name': self.name,
            'severity': self.severity,
            'data': data,
            'timestamp': self.last_triggered.isoformat(),
            'trigger_count': self.trigger_count
        }

        return alert_data


class AlertChannel:
    """Base class for alert notification channels"""

    def send_alert(self, alert_data: Dict) -> bool:
        """Send alert through this channel"""
        raise NotImplementedError


class EmailAlertChannel(AlertChannel):
    """Email notification channel"""

    def __init__(self, smtp_server: str, smtp_port: int, username: str, password: str):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password

    def send_alert(self, alert_data: Dict) -> bool:
        """Send alert via email"""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.username
            msg['To'] = os.getenv('ALERT_EMAIL_RECIPIENT', self.username)
            msg['Subject'] = f"🚨 Trading Alert: {alert_data['rule_name']}"

            body = self._format_email_body(alert_data)
            msg.attach(MIMEText(body, 'html'))

            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(self.username, self.password)
            text = msg.as_string()
            server.sendmail(self.username, msg['To'], text)
            server.quit()

            logger.info(f"Email alert sent for rule: {alert_data['rule_name']}")
            return True

        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
            return False

    def _format_email_body(self, alert_data: Dict) -> str:
        """Format alert data as HTML email"""
        severity_colors = {
            'low': '#28a745',
            'medium': '#ffc107',
            'high': '#dc3545',
            'critical': '#6f42c1'
        }

        color = severity_colors.get(alert_data.get('severity', 'medium'), '#ffc107')

        html = f"""
        <html>
        <body>
            <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
                <h2 style="color: {color};">🚨 Trading Alert</h2>
                <h3>{alert_data['rule_name']}</h3>
                <p><strong>Severity:</strong> <span style="color: {color};">{alert_data['severity'].upper()}</span></p>
                <p><strong>Timestamp:</strong> {alert_data['timestamp']}</p>

                <h4>Alert Details:</h4>
                <pre style="background-color: #f8f9fa; padding: 10px; border-radius: 5px;">
{json.dumps(alert_data['data'], indent=2)}
                </pre>

                <p><strong>Trigger Count:</strong> {alert_data['trigger_count']}</p>

                <hr>
                <p style="color: #6c757d; font-size: 12px;">
                This alert was generated by the Hybrid AI Stock Prediction System.
                </p>
            </div>
        </body>
        </html>
        """

        return html


class WebhookAlertChannel(AlertChannel):
    """Webhook notification channel"""

    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    def send_alert(self, alert_data: Dict) -> bool:
        """Send alert via webhook"""
        try:
            import requests

            response = requests.post(
                self.webhook_url,
                json=alert_data,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )

            if response.status_code == 200:
                logger.info(f"Webhook alert sent for rule: {alert_data['rule_name']}")
                return True
            else:
                logger.error(f"Webhook failed with status: {response.status_code}")
                return False

        except Exception as e:
            logger.error(f"Failed to send webhook alert: {e}")
            return False


class SMSAlertChannel(AlertChannel):
    """SMS notification channel using Twilio"""

    def __init__(self, account_sid: str, auth_token: str, from_number: str, to_number: str):
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number
        self.to_number = to_number

    def send_alert(self, alert_data: Dict) -> bool:
        """Send alert via SMS"""
        try:
            from twilio.rest import Client

            client = Client(self.account_sid, self.auth_token)

            message_body = self._format_sms_body(alert_data)

            message = client.messages.create(
                body=message_body,
                from_=self.from_number,
                to=self.to_number
            )

            logger.info(f"SMS alert sent for rule: {alert_data['rule_name']}")
            return True

        except Exception as e:
            logger.error(f"Failed to send SMS alert: {e}")
            return False

    def _format_sms_body(self, alert_data: Dict) -> str:
        """Format alert data as SMS message"""
        rule_name = alert_data['rule_name']
        severity = alert_data['severity'].upper()

        # Keep SMS short and informative
        message = f"🚨 {severity} ALERT: {rule_name}"

        # Add key data points if they fit
        data = alert_data.get('data', {})
        if 'ticker' in data and 'price' in data:
            message += f" | {data['ticker']}: ${data['price']:.2f}"

        return message[:160]  # SMS length limit


class AlertManager:
    """Main alert management system"""

    def __init__(self):
        self.rules = {}
        self.channels = {}
        self.alert_queue = queue.Queue()
        self.alert_history = []
        self.is_running = False

        # Default alert rules
        self._setup_default_rules()

        # Start alert processing thread
        self._start_alert_processor()

    def _setup_default_rules(self):
        """Set up default alert rules"""

        # Price movement alerts
        self.add_rule(AlertRule(
            rule_id='price_spike',
            name='Price Spike Alert',
            conditions={
                'price_change_percent': {'operator': 'change_percent', 'value': 2.0}
            },
            actions=['email', 'webhook'],
            severity='medium'
        ))

        # Volume spike alerts
        self.add_rule(AlertRule(
            rule_id='volume_spike',
            name='Volume Spike Alert',
            conditions={
                'volume': {'operator': '>', 'value': 1000000}
            },
            actions=['email'],
            severity='low'
        ))

        # News sentiment alerts
        self.add_rule(AlertRule(
            rule_id='negative_news',
            name='Negative News Alert',
            conditions={
                'sentiment': {'operator': '<', 'value': -0.5}
            },
            actions=['email', 'sms'],
            severity='high'
        ))

        # Risk limit breach alerts
        self.add_rule(AlertRule(
            rule_id='risk_breach',
            name='Risk Limit Breach',
            conditions={
                'risk_breached': True
            },
            actions=['email', 'sms'],
            severity='critical'
        ))

    def add_rule(self, rule: AlertRule):
        """Add an alert rule"""
        self.rules[rule.rule_id] = rule
        logger.info(f"Added alert rule: {rule.name}")

    def remove_rule(self, rule_id: str):
        """Remove an alert rule"""
        if rule_id in self.rules:
            del self.rules[rule_id]
            logger.info(f"Removed alert rule: {rule_id}")

    def add_channel(self, channel_id: str, channel: AlertChannel):
        """Add a notification channel"""
        self.channels[channel_id] = channel
        logger.info(f"Added alert channel: {channel_id}")

    def check_alerts(self, data: Dict):
        """Check all rules against incoming data"""
        for rule in self.rules.values():
            if rule.check_condition(data):
                alert_data = rule.trigger(data)
                self.alert_queue.put(alert_data)

                # Add to history
                self.alert_history.append(alert_data)

                # Keep only last 1000 alerts
                if len(self.alert_history) > 1000:
                    self.alert_history = self.alert_history[-1000:]

    def _start_alert_processor(self):
        """Start the alert processing thread"""
        if not self.is_running:
            self.is_running = True
            processor_thread = threading.Thread(target=self._process_alerts)
            processor_thread.daemon = True
            processor_thread.start()

    def _process_alerts(self):
        """Process alerts from the queue"""
        while self.is_running:
            try:
                alert_data = self.alert_queue.get(timeout=1)

                # Send alert through configured channels
                actions = alert_data.get('actions', ['email'])
                for action in actions:
                    if action in self.channels:
                        success = self.channels[action].send_alert(alert_data)
                        if not success:
                            logger.warning(f"Failed to send alert via {action}")

                self.alert_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing alert: {e}")

    def get_alert_history(self, limit: int = 50) -> List[Dict]:
        """Get recent alert history"""
        return self.alert_history[-limit:]

    def get_active_rules(self) -> Dict[str, Dict]:
        """Get information about active rules"""
        return {
            rule_id: {
                'name': rule.name,
                'severity': rule.severity,
                'enabled': rule.enabled,
                'last_triggered': rule.last_triggered.isoformat() if rule.last_triggered else None,
                'trigger_count': rule.trigger_count
            }
            for rule_id, rule in self.rules.items()
        }

    def enable_rule(self, rule_id: str):
        """Enable an alert rule"""
        if rule_id in self.rules:
            self.rules[rule_id].enabled = True
            logger.info(f"Enabled alert rule: {rule_id}")

    def disable_rule(self, rule_id: str):
        """Disable an alert rule"""
        if rule_id in self.rules:
            self.rules[rule_id].enabled = False
            logger.info(f"Disabled alert rule: {rule_id}")

    def stop(self):
        """Stop the alert manager"""
        self.is_running = False
        logger.info("Alert manager stopped")


# Global alert manager instance
alert_manager = AlertManager()

# Setup default channels (would be configured from environment)
def setup_default_channels():
    """Setup default alert channels from environment variables"""

    # Email channel
    smtp_server = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
    smtp_port = int(os.getenv('SMTP_PORT', '587'))
    email_user = os.getenv('EMAIL_USER')
    email_password = os.getenv('EMAIL_PASSWORD')

    if email_user and email_password:
        email_channel = EmailAlertChannel(smtp_server, smtp_port, email_user, email_password)
        alert_manager.add_channel('email', email_channel)

    # Webhook channel
    webhook_url = os.getenv('ALERT_WEBHOOK_URL')
    if webhook_url:
        webhook_channel = WebhookAlertChannel(webhook_url)
        alert_manager.add_channel('webhook', webhook_channel)

    # SMS channel (Twilio)
    twilio_sid = os.getenv('TWILIO_ACCOUNT_SID')
    twilio_token = os.getenv('TWILIO_AUTH_TOKEN')
    twilio_from = os.getenv('TWILIO_FROM_NUMBER')
    twilio_to = os.getenv('ALERT_PHONE_NUMBER')

    if all([twilio_sid, twilio_token, twilio_from, twilio_to]):
        sms_channel = SMSAlertChannel(twilio_sid, twilio_token, twilio_from, twilio_to)
        alert_manager.add_channel('sms', sms_channel)

# Setup channels on import
setup_default_channels()

if __name__ == "__main__":
    # Example usage
    import time

    # Test alert
    test_data = {
        'ticker': 'AAPL',
        'price': 150.50,
        'price_change_percent': 3.2,
        'volume': 1200000
    }

    alert_manager.check_alerts(test_data)

    # Keep running to process alerts
    time.sleep(5)
    alert_manager.stop()