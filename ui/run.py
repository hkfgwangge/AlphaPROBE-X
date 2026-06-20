"""
AlphaPROBE-X 系统启动入口
负责：登录 → 主界面 的完整流程
"""

import tkinter as tk
from tkinter import messagebox
import sys
import os

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui.login import LoginWindow
from ui.main import MainConsole
from db import Database
from ai_core.ai_engine import AIEngine


def start_app():
    """
    启动应用程序
    流程：登录窗口 → 验证成功 → 主控制台
    """
    try:
        # 1. 初始化数据库
        print("📁 初始化数据库...")
        db = Database()

        # 2. 初始化 AI 引擎
        print("🧠 初始化 AI 引擎...")
        ai_engine = AIEngine(db)

        # 3. 创建登录窗口
        login_root = tk.Tk()
        login_app = LoginWindow(login_root)
        login_root.mainloop()

        # 4. 登录成功 → 创建主窗口
        if login_app.user_role:
            print(f"✅ 用户 {login_app.username} ({login_app.user_role}) 登录成功")

            main_root = tk.Tk()
            main_app = MainConsole(
                root=main_root,
                user_role=login_app.user_role,
                user_id=login_app.user_id,
                username=login_app.username,
                db=db,
                ai_engine=ai_engine
            )

            # 关闭主窗口时返回登录页（退出登录）
            def on_close():
                main_root.destroy()
                # 重新启动登录流程
                start_app()

            main_root.protocol("WM_DELETE_WINDOW", on_close)
            main_root.mainloop()

        else:
            print("已取消登录")

    except ImportError as e:
        print(f"❌ 模块导入失败: {e}")
        print("请检查项目结构是否正确")
        print("需要的模块：")
        print("  - db (Database)")
        print("  - auth (UserManager)")
        print("  - ai_core (AIEngine)")
        input("按回车键退出...")

    except Exception as e:
        print(f"❌ 系统启动失败: {e}")
        import traceback
        traceback.print_exc()
        input("按回车键退出...")


if __name__ == "__main__":
    print("=" * 50)
    print("AlphaPROBE-X 智能因子挖掘系统")
    print("=" * 50)
    start_app()