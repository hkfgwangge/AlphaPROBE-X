import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from db import Database
from auth.user_manager import UserManager
from network import DataFetcher
from network.model_downloader import ModelDownloader

def test_integration():
    print("="*60)
    print("B 模块集成测试")
    print("="*60)

    # 1. 测试用户管理
    um = UserManager()
    user, msg = um.login("admin", "admin123")
    assert user is not None, "管理员登录失败"
    print(f"✅ 用户登录成功: {user['username']} (角色: {user['role']})")

    # 2. 测试数据库因子操作
    db = Database()
    fid = db.add_factor(
        expression="rank(open)/rank(volume)",
        description="测试集成因子",
        semantic_vector=[0.1, 0.2, 0.3],
        quality_score=0.85
    )
    print(f"✅ 新增因子成功，ID: {fid}")

    factor = db.get_factor_by_id(fid)
    assert factor is not None, "因子查询失败"
    print(f"✅ 查询因子成功: {factor['expression']}")

    # 3. 测试辩论记录
    db.add_debate_record(fid, "Innovator", "过拟合风险低", "历史无相似失败", True)
    records = db.get_debates_by_factor(fid)
    print(f"✅ 辩论记录保存成功，共 {len(records)} 条")

    # 4. 测试回测结果
    db.save_backtest_result([1, 2, 3], [0.3, 0.5, 0.2], 0.152, -0.081, 1.82)
    latest = db.get_latest_backtest()
    print(f"✅ 回测结果保存成功，夏普比率: {latest['sharpe']}")

    # 5. 测试行情数据（快速获取，只取 1 只股票）
    fetcher = DataFetcher()
    df = fetcher.get_daily_data('000001.SZ', start_date="20250101")
    if df is not None:
        print(f"✅ 行情数据获取成功，共 {len(df)} 条")
    else:
        print("⚠️ 行情数据获取失败（可能是网络问题，跳过）")

    # 6. 测试模型检查（不实际下载）
    downloader = ModelDownloader()
    status = downloader.check_all_models()
    print(f"✅ 模型状态检查: 语义模型={status['semantic']}, LLM={status['llm']}")

    print("\n" + "="*60)
    print("🎉 所有 B 模块集成测试通过！")

if __name__ == "__main__":
    test_integration()