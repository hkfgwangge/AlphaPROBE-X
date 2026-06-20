"""
数据库模块 - Database类
负责所有数据持久化操作
"""

import sqlite3
import hashlib
import json
import os


class Database:
    def __init__(self, db_path="data/alpha_probe.db"):
        """初始化数据库连接"""
        # 确保 data 目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self):
        """创建所有表"""
        # users 表
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # factors 表
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS factors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expression TEXT NOT NULL,
                description TEXT,
                semantic_vector TEXT,
                quality_score REAL DEFAULT 0.5,
                parent_id INTEGER,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (parent_id) REFERENCES factors(id)
            )
        ''')

        # debate_records 表
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS debate_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                factor_id INTEGER NOT NULL,
                proposer TEXT,
                critic_opinion TEXT,
                historian_feedback TEXT,
                passed INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (factor_id) REFERENCES factors(id) ON DELETE CASCADE
            )
        ''')

        # backtest_results 表
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                factor_ids TEXT,
                weights TEXT,
                portfolio_return REAL,
                max_drawdown REAL,
                sharpe REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        self.conn.commit()

        # 创建默认管理员账号
        self._create_default_admin()

    def _create_default_admin(self):
        """创建默认管理员账号"""
        admin_pwd = hashlib.sha256("admin123".encode()).hexdigest()
        try:
            self.conn.execute(
                "INSERT OR IGNORE INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                ("admin", admin_pwd, "admin")
            )
            self.conn.commit()
        except:
            pass

    def get_conn(self):
        """获取数据库连接"""
        return self.conn

    # ==================== 用户管理 ====================

    def register_user(self, username: str, password: str, role: str = "user"):
        """注册新用户"""
        cursor = self.conn.execute(
            "SELECT id FROM users WHERE username = ?",
            (username,)
        )
        if cursor.fetchone():
            return False, "用户名已存在"

        password_hash = hashlib.sha256(password.encode()).hexdigest()
        try:
            cursor = self.conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, password_hash, role)
            )
            self.conn.commit()
            return True, cursor.lastrowid
        except Exception as e:
            return False, f"注册失败: {str(e)}"

    def verify_user(self, username: str, password: str):
        """验证用户登录"""
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        cursor = self.conn.execute(
            "SELECT id, username, role FROM users WHERE username = ? AND password_hash = ?",
            (username, password_hash)
        )
        row = cursor.fetchone()
        if row:
            return True, {"id": row[0], "username": row[1], "role": row[2]}
        return False, "用户名或密码错误"

    def get_user_role(self, username: str):
        """获取用户角色"""
        cursor = self.conn.execute("SELECT role FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        return row[0] if row else None

    # ==================== 因子管理 ====================

    def add_factor(self, expression, description, semantic_vector, quality_score, parent_id=None):
        vector_json = json.dumps(semantic_vector) if semantic_vector else None
        cursor = self.conn.execute(
            "INSERT INTO factors (expression, description, semantic_vector, quality_score, parent_id, status) VALUES (?, ?, ?, ?, ?, 'approved')",
            (expression, description, vector_json, quality_score, parent_id)
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_all_factors(self, status=None):
        """获取所有因子"""
        if status:
            cursor = self.conn.execute(
                "SELECT * FROM factors WHERE status = ? ORDER BY created_at DESC",
                (status,)
            )
        else:
            cursor = self.conn.execute("SELECT * FROM factors ORDER BY created_at DESC")

        factors = []
        for row in cursor.fetchall():
            factor = dict(row)
            if factor.get('semantic_vector'):
                factor['semantic_vector'] = json.loads(factor['semantic_vector'])
            factors.append(factor)
        return factors

    def get_factor_by_id(self, factor_id):
        """根据ID获取因子"""
        cursor = self.conn.execute("SELECT * FROM factors WHERE id = ?", (factor_id,))
        row = cursor.fetchone()
        if row:
            factor = dict(row)
            if factor.get('semantic_vector'):
                factor['semantic_vector'] = json.loads(factor['semantic_vector'])
            return factor
        return None

    def update_factor_status(self, factor_id, status):
        """更新因子状态"""
        self.conn.execute("UPDATE factors SET status = ? WHERE id = ?", (status, factor_id))
        self.conn.commit()

    def update_factor_quality(self, factor_id, quality_score):
        """更新因子质量评分"""
        self.conn.execute("UPDATE factors SET quality_score = ? WHERE id = ?", (quality_score, factor_id))
        self.conn.commit()

    def delete_factor(self, factor_id):
        """删除因子"""
        self.conn.execute("DELETE FROM factors WHERE id = ?", (factor_id,))
        self.conn.commit()

    # ==================== 辩论记录 ====================

    def add_debate_record(self, factor_id, proposer, critic_opinion, historian_feedback, passed):
        """添加辩论记录"""
        passed_int = 1 if passed else 0
        self.conn.execute(
            "INSERT INTO debate_records (factor_id, proposer, critic_opinion, historian_feedback, passed) VALUES (?, ?, ?, ?, ?)",
            (factor_id, proposer, critic_opinion, historian_feedback, passed_int)
        )
        self.conn.commit()

    def get_debates_by_factor(self, factor_id):
        """获取某个因子的辩论记录"""
        cursor = self.conn.execute(
            "SELECT * FROM debate_records WHERE factor_id = ? ORDER BY created_at DESC",
            (factor_id,)
        )
        return [dict(row) for row in cursor.fetchall()]

    # ==================== 回测结果 ====================

    def save_backtest_result(self, factor_ids, weights, portfolio_return, max_drawdown, sharpe, returns=None):
        """
        保存回测结果（支持存储收益序列）
        """
        import json
        factor_ids_json = json.dumps(factor_ids)
        weights_json = json.dumps(weights)

        # 如果有 returns 序列，也存进去
        returns_json = json.dumps(returns) if returns is not None else None

        cursor = self.conn.execute(
            """INSERT INTO backtest_results 
               (factor_ids, weights, portfolio_return, max_drawdown, sharpe, returns_json) 
               VALUES (?, ?, ?, ?, ?, ?)""",
            (factor_ids_json, weights_json, portfolio_return, max_drawdown, sharpe, returns_json)
        )
        self.conn.commit()

    def get_latest_backtest(self):
        """获取最近一次回测结果"""
        cursor = self.conn.execute(
            "SELECT * FROM backtest_results ORDER BY created_at DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row:
            result = dict(row)
            result['factor_ids'] = json.loads(result['factor_ids'])
            result['weights'] = json.loads(result['weights'])
            return result
        return None

    def get_all_backtests(self, limit=20):
        """获取回测历史"""
        cursor = self.conn.execute(
            "SELECT * FROM backtest_results ORDER BY created_at DESC LIMIT ?",
            (limit,)
        )
        results = []
        for row in cursor.fetchall():
            r = dict(row)
            r['factor_ids'] = json.loads(r['factor_ids'])
            r['weights'] = json.loads(r['weights'])
            results.append(r)
        return results

    def __del__(self):
        """析构函数：关闭数据库连接"""
        if hasattr(self, 'conn'):
            self.conn.close()