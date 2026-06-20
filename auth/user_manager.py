import hashlib
import secrets
import sqlite3
import os
import sys

# 添加项目根目录到路径（方便导入db模块）
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import Database


class UserManager:
    def __init__(self):
        self.db = Database()
        # 确保管理员账户存在（密码: admin123）
        self._ensure_admin()

    def _hash_password(self, password):
        """使用PBKDF2加盐哈希密码"""
        salt = secrets.token_hex(8)  # 16字符盐值
        pwd_hash = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            100000
        )
        return f"{salt}${pwd_hash.hex()}"

    def _verify_password(self, stored, provided):
        """验证密码"""
        if '$' not in stored:
            # 兼容旧格式（直接存储的哈希，不安全，但这里简单处理）
            return stored == hashlib.sha256(provided.encode()).hexdigest()
        salt, hash_val = stored.split('$')
        pwd_hash = hashlib.pbkdf2_hmac(
            'sha256',
            provided.encode('utf-8'),
            salt.encode('utf-8'),
            100000
        )
        return pwd_hash.hex() == hash_val

    def register(self, username, password, role='user'):
        """
        注册新用户
        :return: (success, message)
        """
        if not username or not password:
            return False, "用户名和密码不能为空"
        if len(password) < 3:
            return False, "密码长度至少3位"

        with self.db.get_conn() as conn:
            # 检查用户名是否已存在
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing:
                return False, "用户名已存在"

            pwd_hash = self._hash_password(password)
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, pwd_hash, role)
            )
            return True, "注册成功"

    def login(self, username, password):
        """
        用户登录
        :return: (user_dict, message)  user_dict包含id, username, role；失败时user_dict为None
        """
        with self.db.get_conn() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, role FROM users WHERE username = ?",
                (username,)
            ).fetchone()
            if not row:
                return None, "用户名不存在"
            if self._verify_password(row['password_hash'], password):
                user_info = {
                    "id": row['id'],
                    "username": row['username'],
                    "role": row['role']
                }
                return user_info, "登录成功"
            return None, "密码错误"

    def get_user_role(self, username):
        """获取用户角色，返回 'admin' 或 'user' 或 None"""
        with self.db.get_conn() as conn:
            row = conn.execute(
                "SELECT role FROM users WHERE username = ?", (username,)
            ).fetchone()
            return row['role'] if row else None

    def change_password(self, username, old_password, new_password):
        """修改密码"""
        # 先验证旧密码
        user, msg = self.login(username, old_password)
        if not user:
            return False, "旧密码错误"
        if len(new_password) < 3:
            return False, "新密码长度至少3位"

        new_hash = self._hash_password(new_password)
        with self.db.get_conn() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE username = ?",
                (new_hash, username)
            )
            return True, "密码修改成功"

    def list_all_users(self):
        """获取所有用户列表（管理员功能）"""
        with self.db.get_conn() as conn:
            rows = conn.execute("SELECT id, username, role, created_at FROM users").fetchall()
            return [dict(r) for r in rows]

    def delete_user(self, user_id):
        """删除用户（管理员功能）"""
        with self.db.get_conn() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def _ensure_admin(self):
        """确保存在admin账户，如果不存在则创建（密码admin123）"""
        admin_exists = self.get_user_role("admin") is not None
        if not admin_exists:
            self.register("admin", "admin123", role="admin")
            print("默认管理员账户已创建: 用户名=admin, 密码=admin123")