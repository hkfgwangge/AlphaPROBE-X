"""
AlphaPROBE-X 智能因子挖掘系统 - 程序入口
直接启动 Tkinter GUI 应用
"""

import sys
import os

# 添加项目根目录到 Python 路径，确保所有模块能被正确导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("  AlphaPROBE-X 智能因子挖掘系统")
    print("=" * 60)
    print()

    # 检查项目结构是否完整
    required_folders = ['db', 'auth', 'network', 'ai_core', 'ui']
    missing = []
    for folder in required_folders:
        if not os.path.exists(os.path.join(os.path.dirname(__file__), folder)):
            missing.append(folder)

    if missing:
        print("❌ 项目结构不完整，缺少以下文件夹：")
        for m in missing:
            print(f"   - {m}")
        print()
        print("请确保以下目录结构存在：")
        print("  pythonProject9/")
        print("  ├── db/          # B同学 数据库模块")
        print("  ├── auth/        # B同学 认证模块")
        print("  ├── network/     # B同学 网络模块")
        print("  ├── advanced/    # B同学 日志模块")
        print("  ├── ai_core/     # C同学 AI核心引擎")
        print("  └── ui/          # A同学 UI界面")
        input("\n按回车键退出...")
        return

    try:
        # 验证 B 同学数据库模块
        from db import Database
        print("✅ 数据库模块 (db) 加载成功")

        # 验证 A 同学 UI 模块
        from ui.run import start_app
        print("✅ UI模块 (ui) 加载成功")

        print()
        print("=" * 60)
        print("  正在启动图形界面...")
        print("=" * 60)
        print()

        # 启动 Tkinter 应用
        start_app()

    except ImportError as e:
        print()
        print("=" * 60)
        print("  ❌ 模块导入失败")
        print("=" * 60)
        print()
        print(f"错误信息: {e}")
        print()
        print("请检查：")
        print("  1. 所有文件夹中是否有 __init__.py 文件")
        print("  2. B同学的 db/database.py 是否存在")
        print("  3. A同学的 ui/run.py, ui/login.py, ui/main.py 是否存在")
        print("  4. C同学的 ai_core/ 中所有 .py 文件是否存在")
        print()
        print("完整的项目结构应为：")
        print("  pythonProject9/")
        print("  ├── db/")
        print("  │   ├── __init__.py")
        print("  │   └── database.py")
        print("  ├── auth/")
        print("  │   ├── __init__.py")
        print("  │   └── user_manager.py")
        print("  ├── network/")
        print("  │   ├── __init__.py")
        print("  │   ├── data_fetcher.py")
        print("  │   └── model_downloader.py")
        print("  ├── advanced/")
        print("  │   ├── __init__.py")
        print("  │   └── logger.py")
        print("  ├── ai_core/")
        print("  │   ├── __init__.py")
        print("  │   ├── config.py")
        print("  │   ├── models.py")
        print("  │   ├── factor_engine.py")
        print("  │   ├── semantic_retriever.py")
        print("  │   ├── multi_agent_debate.py")
        print("  │   ├── portfolio_optimizer.py")
        print("  │   └── ai_engine.py")
        print("  ├── ui/")
        print("  │   ├── __init__.py")
        print("  │   ├── login.py")
        print("  │   ├── main.py")
        print("  │   └── run.py")
        print("  ├── data/")
        print("  ├── tests/")
        print("  └── main.py")

        input("\n按回车键退出...")

    except Exception as e:
        print()
        print("=" * 60)
        print("  ❌ 系统启动失败")
        print("=" * 60)
        print()
        print(f"错误信息: {e}")
        print()
        import traceback
        traceback.print_exc()
        input("\n按回车键退出...")


if __name__ == "__main__":
    main()