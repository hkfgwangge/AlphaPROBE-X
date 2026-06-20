"""
AlphaPROBE-X 登录窗口
对接 B同学 Database 模块，使用 SQLite 验证用户
"""

import tkinter as tk
from tkinter import messagebox
from db import Database


class LoginWindow:
    def __init__(self, root):
        # 窗口基础配置
        self.root = root
        self.root.title("AlphaPROBE-X 智能因子挖掘系统 - 登录")
        self.root.geometry("320x260")
        self.root.resizable(False, False)
        self.user_role = None
        self.user_id = None
        self.username = None

        # 初始化数据库连接
        self.db = Database()

        # 页面标题
        title_label = tk.Label(root, text="AlphaPROBE-X 因子挖掘系统",
                                font=("微软雅黑", 16, "bold"))
        title_label.pack(pady=15)

        # 1. 用户名输入区域
        user_label = tk.Label(root, text="用户名：", font=("微软雅黑", 10))
        user_label.pack()
        self.user_entry = tk.Entry(root, width=28, font=("微软雅黑", 10))
        self.user_entry.pack(pady=4)

        # 2. 密码输入区域
        pwd_label = tk.Label(root, text="密    码：", font=("微软雅黑", 10))
        pwd_label.pack()
        self.pwd_entry = tk.Entry(root, width=28, font=("微软雅黑", 10), show="*")
        self.pwd_entry.pack(pady=4)

        # 3. 功能按钮
        self.login_btn = tk.Button(root, text="登录", command=self.login_check,
                                   width=12, bg="#409EFF", fg="white", font=("微软雅黑", 10))
        self.login_btn.pack(pady=8)

        self.register_btn = tk.Button(root, text="注册新用户", command=self.register_user,
                                      width=12, bg="#67C23A", fg="white", font=("微软雅黑", 10))
        self.register_btn.pack(pady=4)

        # 绑定回车键触发登录
        root.bind('<Return>', lambda event: self.login_check())

    def login_check(self):
        """登录校验 - 对接 B同学数据库"""
        username = self.user_entry.get().strip()
        password = self.pwd_entry.get().strip()

        # 非空校验
        if not username or not password:
            messagebox.showwarning("输入提示", "用户名和密码不能为空！")
            return

        try:
            success, result = self.db.verify_user(username, password)

            if success:
                # result 是用户字典：{'id': 1, 'username': 'admin', 'role': 'admin'}
                self.user_id = result['id']
                self.username = result['username']
                self.user_role = result['role']

                role_name = '管理员' if self.user_role == 'admin' else '普通用户'
                messagebox.showinfo("登录成功", f"欢迎 {username}，当前身份：{role_name}")
                self.root.destroy()  # 关闭登录窗口
            else:
                # result 是错误信息字符串
                messagebox.showerror("登录失败", result)

        except Exception as e:
            messagebox.showerror("系统错误", f"数据库连接失败：{str(e)}\n请检查数据库文件是否存在")

    def register_user(self):
        """注册新用户 - 对接 B同学数据库"""
        username = self.user_entry.get().strip()
        password = self.pwd_entry.get().strip()

        if not username or not password:
            messagebox.showwarning("输入提示", "用户名和密码不能为空！")
            return

        try:
            success, result = self.db.register_user(username, password, role="user")

            if success:
                messagebox.showinfo("注册成功", f"账号 {username} 注册完成！\n默认权限：普通用户\n请重新登录。")
                self.user_entry.delete(0, tk.END)
                self.pwd_entry.delete(0, tk.END)
                self.user_entry.focus()
            else:
                messagebox.showwarning("注册提示", result)  # result 是错误信息

        except Exception as e:
            messagebox.showerror("系统错误", f"注册失败：{str(e)}")