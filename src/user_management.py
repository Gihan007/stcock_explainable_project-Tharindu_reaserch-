"""
User Management and Permissions System
Provides enterprise-grade user authentication, authorization, and role-based access control
"""

import hashlib
import secrets
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple
import logging
import jwt
from functools import wraps
import sqlite3
from contextlib import contextmanager
import bcrypt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class User:
    """User model with authentication and profile information"""

    def __init__(self, user_id: str, username: str, email: str, role: str = 'user',
                 is_active: bool = True, created_at: datetime = None):
        self.user_id = user_id
        self.username = username
        self.email = email
        self.role = role
        self.is_active = is_active
        self.created_at = created_at or datetime.now()
        self.last_login = None
        self.password_hash = None
        self.api_key = None
        self.permissions = set()

    def set_password(self, password: str):
        """Hash and set password"""
        self.password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

    def check_password(self, password: str) -> bool:
        """Verify password"""
        if not self.password_hash:
            return False
        return bcrypt.checkpw(password.encode('utf-8'), self.password_hash.encode('utf-8'))

    def generate_api_key(self) -> str:
        """Generate a new API key"""
        self.api_key = secrets.token_urlsafe(32)
        return self.api_key

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'user_id': self.user_id,
            'username': self.username,
            'email': self.email,
            'role': self.role,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat(),
            'last_login': self.last_login.isoformat() if self.last_login else None,
            'permissions': list(self.permissions)
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'User':
        """Create user from dictionary"""
        user = cls(
            user_id=data['user_id'],
            username=data['username'],
            email=data['email'],
            role=data.get('role', 'user'),
            is_active=data.get('is_active', True),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None
        )
        user.last_login = datetime.fromisoformat(data['last_login']) if data.get('last_login') else None
        user.permissions = set(data.get('permissions', []))
        user.password_hash = data.get('password_hash')
        user.api_key = data.get('api_key')
        return user


class Role:
    """Role definition with associated permissions"""

    def __init__(self, name: str, description: str = "", permissions: Set[str] = None):
        self.name = name
        self.description = description
        self.permissions = permissions or set()

    def add_permission(self, permission: str):
        """Add a permission to the role"""
        self.permissions.add(permission)

    def remove_permission(self, permission: str):
        """Remove a permission from the role"""
        self.permissions.discard(permission)

    def has_permission(self, permission: str) -> bool:
        """Check if role has a specific permission"""
        return permission in self.permissions


class PermissionManager:
    """Manages permissions and roles"""

    def __init__(self):
        self.roles: Dict[str, Role] = {}
        self._initialize_default_roles()

    def _initialize_default_roles(self):
        """Initialize default roles and permissions"""

        # Admin role - full access
        admin_role = Role("admin", "Administrator with full system access")
        admin_permissions = {
            "read:predictions", "write:predictions", "delete:predictions",
            "read:data", "write:data", "delete:data",
            "read:users", "write:users", "delete:users",
            "read:alerts", "write:alerts", "delete:alerts",
            "read:backtests", "write:backtests", "delete:backtests",
            "read:portfolio", "write:portfolio", "delete:portfolio",
            "admin:system", "admin:users", "admin:security"
        }
        for perm in admin_permissions:
            admin_role.add_permission(perm)
        self.roles["admin"] = admin_role

        # Analyst role - read/write access to analysis features
        analyst_role = Role("analyst", "Financial analyst with analysis capabilities")
        analyst_permissions = {
            "read:predictions", "write:predictions",
            "read:data", "write:data",
            "read:alerts", "write:alerts",
            "read:backtests", "write:backtests",
            "read:portfolio", "write:portfolio"
        }
        for perm in analyst_permissions:
            analyst_role.add_permission(perm)
        self.roles["analyst"] = analyst_role

        # Trader role - trading and portfolio management
        trader_role = Role("trader", "Trader with portfolio management access")
        trader_permissions = {
            "read:predictions",
            "read:data",
            "read:alerts",
            "read:portfolio", "write:portfolio",
            "read:backtests"
        }
        for perm in trader_permissions:
            trader_role.add_permission(perm)
        self.roles["trader"] = trader_role

        # Viewer role - read-only access
        viewer_role = Role("viewer", "Read-only access to system data")
        viewer_permissions = {
            "read:predictions",
            "read:data",
            "read:alerts",
            "read:portfolio",
            "read:backtests"
        }
        for perm in viewer_permissions:
            viewer_role.add_permission(perm)
        self.roles["viewer"] = viewer_role

    def create_role(self, name: str, description: str = "", permissions: Set[str] = None) -> Role:
        """Create a new custom role"""
        if name in self.roles:
            raise ValueError(f"Role '{name}' already exists")
        role = Role(name, description, permissions)
        self.roles[name] = role
        return role

    def get_role(self, name: str) -> Optional[Role]:
        """Get a role by name"""
        return self.roles.get(name)

    def get_user_permissions(self, user: User) -> Set[str]:
        """Get all permissions for a user based on their role"""
        role = self.get_role(user.role)
        if not role:
            return set()
        return role.permissions.union(user.permissions)  # User-specific permissions override


class JWTManager:
    """Handles JWT token creation and validation"""

    def __init__(self, secret_key: str = None, algorithm: str = "HS256"):
        self.secret_key = secret_key or os.getenv("JWT_SECRET_KEY", secrets.token_hex(32))
        self.algorithm = algorithm
        self.access_token_expire_minutes = 30
        self.refresh_token_expire_days = 7

    def create_access_token(self, data: Dict, expires_delta: timedelta = None) -> str:
        """Create JWT access token"""
        to_encode = data.copy()
        expire = datetime.utcnow() + (expires_delta or timedelta(minutes=self.access_token_expire_minutes))
        to_encode.update({"exp": expire, "type": "access"})
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt

    def create_refresh_token(self, data: Dict) -> str:
        """Create JWT refresh token"""
        to_encode = data.copy()
        expire = datetime.utcnow() + timedelta(days=self.refresh_token_expire_days)
        to_encode.update({"exp": expire, "type": "refresh"})
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt

    def verify_token(self, token: str) -> Optional[Dict]:
        """Verify and decode JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None

    def refresh_access_token(self, refresh_token: str) -> Optional[str]:
        """Create new access token from refresh token"""
        payload = self.verify_token(refresh_token)
        if not payload or payload.get("type") != "refresh":
            return None

        # Create new access token with same data
        user_data = {k: v for k, v in payload.items() if k not in ["exp", "type"]}
        return self.create_access_token(user_data)


class UserDatabase:
    """SQLite-based user database"""

    def __init__(self, db_path: str = "users.db"):
        self.db_path = db_path
        self._initialize_db()

    @contextmanager
    def _get_connection(self):
        """Context manager for database connections"""
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _initialize_db(self):
        """Initialize database tables"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT DEFAULT 'user',
                    is_active BOOLEAN DEFAULT 1,
                    api_key TEXT,
                    created_at TEXT NOT NULL,
                    last_login TEXT
                )
            ''')

            # User permissions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_permissions (
                    user_id TEXT,
                    permission TEXT,
                    PRIMARY KEY (user_id, permission),
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            ''')

            # Sessions table for refresh tokens
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    refresh_token TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            ''')

            conn.commit()

    def create_user(self, user: User) -> bool:
        """Create a new user in the database"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO users (user_id, username, email, password_hash, role, is_active, api_key, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    user.user_id,
                    user.username,
                    user.email,
                    user.password_hash,
                    user.role,
                    user.is_active,
                    user.api_key,
                    user.created_at.isoformat()
                ))

                # Add user-specific permissions
                for permission in user.permissions:
                    cursor.execute('''
                        INSERT INTO user_permissions (user_id, permission)
                        VALUES (?, ?)
                    ''', (user.user_id, permission))

                conn.commit()
                return True
        except sqlite3.IntegrityError:
            return False

    def get_user(self, user_id: str = None, username: str = None, email: str = None) -> Optional[User]:
        """Get user by ID, username, or email"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            if user_id:
                cursor.execute('SELECT * FROM users WHERE user_id = ?', (user_id,))
            elif username:
                cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
            elif email:
                cursor.execute('SELECT * FROM users WHERE email = ?', (email,))
            else:
                return None

            row = cursor.fetchone()
            if not row:
                return None

            # Get user permissions
            cursor.execute('SELECT permission FROM user_permissions WHERE user_id = ?', (row[0],))
            permissions = {perm[0] for perm in cursor.fetchall()}

            user = User(
                user_id=row[0],
                username=row[1],
                email=row[2],
                role=row[4],
                is_active=bool(row[5]),
                created_at=datetime.fromisoformat(row[7])
            )
            user.password_hash = row[3]
            user.api_key = row[6]
            user.permissions = permissions
            user.last_login = datetime.fromisoformat(row[8]) if row[8] else None

            return user

    def update_user(self, user: User) -> bool:
        """Update user information"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    UPDATE users SET
                        username = ?, email = ?, role = ?, is_active = ?,
                        api_key = ?, last_login = ?
                    WHERE user_id = ?
                ''', (
                    user.username,
                    user.email,
                    user.role,
                    user.is_active,
                    user.api_key,
                    user.last_login.isoformat() if user.last_login else None,
                    user.user_id
                ))

                # Update permissions
                cursor.execute('DELETE FROM user_permissions WHERE user_id = ?', (user.user_id,))
                for permission in user.permissions:
                    cursor.execute('''
                        INSERT INTO user_permissions (user_id, permission)
                        VALUES (?, ?)
                    ''', (user.user_id, permission))

                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Error updating user: {e}")
            return False

    def delete_user(self, user_id: str) -> bool:
        """Delete a user"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM user_permissions WHERE user_id = ?', (user_id,))
                cursor.execute('DELETE FROM sessions WHERE user_id = ?', (user_id,))
                cursor.execute('DELETE FROM users WHERE user_id = ?', (user_id,))
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Error deleting user: {e}")
            return False

    def authenticate_user(self, username: str, password: str) -> Optional[User]:
        """Authenticate user with username/password"""
        user = self.get_user(username=username)
        if not user or not user.is_active:
            return None

        if user.check_password(password):
            user.last_login = datetime.now()
            self.update_user(user)
            return user

        return None

    def get_user_by_api_key(self, api_key: str) -> Optional[User]:
        """Get user by API key"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT user_id FROM users WHERE api_key = ?', (api_key,))
            row = cursor.fetchone()
            if row:
                return self.get_user(user_id=row[0])
        return None

    def store_refresh_token(self, session_id: str, user_id: str, refresh_token: str,
                           expires_at: datetime):
        """Store refresh token for session management"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO sessions (session_id, user_id, refresh_token, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                session_id,
                user_id,
                refresh_token,
                datetime.now().isoformat(),
                expires_at.isoformat()
            ))
            conn.commit()

    def get_refresh_token(self, session_id: str) -> Optional[Tuple[str, str]]:
        """Get refresh token by session ID"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT user_id, refresh_token FROM sessions WHERE session_id = ?', (session_id,))
            row = cursor.fetchone()
            return (row[0], row[1]) if row else None


class AuthManager:
    """Main authentication and authorization manager"""

    def __init__(self, db_path: str = "users.db"):
        self.db = UserDatabase(db_path)
        self.jwt_manager = JWTManager()
        self.permission_manager = PermissionManager()

    def register_user(self, username: str, email: str, password: str, role: str = "user") -> Optional[User]:
        """Register a new user"""
        if self.db.get_user(username=username) or self.db.get_user(email=email):
            return None  # User already exists

        user = User(
            user_id=secrets.token_hex(16),
            username=username,
            email=email,
            role=role
        )
        user.set_password(password)
        user.generate_api_key()

        if self.db.create_user(user):
            return user
        return None

    def authenticate(self, username: str, password: str) -> Optional[Dict]:
        """Authenticate user and return tokens"""
        user = self.db.authenticate_user(username, password)
        if not user:
            return None

        # Create tokens
        token_data = {"sub": user.user_id, "username": user.username, "role": user.role}
        access_token = self.jwt_manager.create_access_token(token_data)
        refresh_token = self.jwt_manager.create_refresh_token(token_data)

        # Store refresh token
        session_id = secrets.token_hex(16)
        expires_at = datetime.now() + timedelta(days=7)
        self.db.store_refresh_token(session_id, user.user_id, refresh_token, expires_at)

        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "session_id": session_id,
            "user": user.to_dict()
        }

    def refresh_token(self, refresh_token: str, session_id: str) -> Optional[str]:
        """Refresh access token"""
        stored_data = self.db.get_refresh_token(session_id)
        if not stored_data or stored_data[1] != refresh_token:
            return None

        return self.jwt_manager.refresh_access_token(refresh_token)

    def verify_token(self, token: str) -> Optional[Dict]:
        """Verify JWT token and return user info"""
        payload = self.jwt_manager.verify_token(token)
        if not payload:
            return None

        user = self.db.get_user(user_id=payload.get("sub"))
        if not user or not user.is_active:
            return None

        return {
            "user": user,
            "token_data": payload
        }

    def authenticate_api_key(self, api_key: str) -> Optional[User]:
        """Authenticate using API key"""
        return self.db.get_user_by_api_key(api_key)

    def check_permission(self, user: User, permission: str) -> bool:
        """Check if user has a specific permission"""
        user_permissions = self.permission_manager.get_user_permissions(user)
        return permission in user_permissions

    def get_user(self, user_id: str) -> Optional[User]:
        """Get user by ID"""
        return self.db.get_user(user_id=user_id)

    def update_user(self, user: User) -> bool:
        """Update user information"""
        return self.db.update_user(user)

    def delete_user(self, user_id: str) -> bool:
        """Delete user"""
        return self.db.delete_user(user_id)

    def list_users(self) -> List[User]:
        """List all users"""
        # This would require a more complex query - simplified for now
        users = []
        with self.db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT user_id FROM users')
            for row in cursor.fetchall():
                user = self.db.get_user(user_id=row[0])
                if user:
                    users.append(user)
        return users


# Flask decorators for authentication
def require_auth(f):
    """Decorator to require authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        from flask import request, g, jsonify

        auth_header = request.headers.get('Authorization', '')
        api_key = request.headers.get('X-API-Key')

        if api_key:
            # API key authentication
            user = g.auth_manager.authenticate_api_key(api_key)
            if not user:
                return jsonify({"error": "Invalid API key"}), 401
        elif auth_header.startswith('Bearer '):
            # JWT authentication
            token = auth_header.split(' ')[1]
            auth_result = g.auth_manager.verify_token(token)
            if not auth_result:
                return jsonify({"error": "Invalid or expired token"}), 401
            user = auth_result['user']
        else:
            return jsonify({"error": "Authentication required"}), 401

        g.current_user = user
        return f(*args, **kwargs)

    return decorated_function


def require_permission(permission: str):
    """Decorator to require specific permission"""
    def decorator(f):
        @wraps(f)
        @require_auth
        def decorated_function(*args, **kwargs):
            from flask import g, jsonify

            if not g.auth_manager.check_permission(g.current_user, permission):
                return jsonify({"error": "Insufficient permissions"}), 403

            return f(*args, **kwargs)
        return decorated_function
    return decorator


if __name__ == "__main__":
    # Example usage
    auth_manager = AuthManager()

    # Register a new user
    user = auth_manager.register_user("testuser", "test@example.com", "password123", "analyst")
    if user:
        print(f"Created user: {user.username}")

        # Authenticate
        tokens = auth_manager.authenticate("testuser", "password123")
        if tokens:
            print("Authentication successful")
            print(f"Access token: {tokens['access_token'][:50]}...")

            # Verify token
            verified = auth_manager.verify_token(tokens['access_token'])
            if verified:
                print(f"Token verified for user: {verified['user'].username}")

                # Check permissions
                has_permission = auth_manager.check_permission(verified['user'], "read:predictions")
                print(f"Has read:predictions permission: {has_permission}")