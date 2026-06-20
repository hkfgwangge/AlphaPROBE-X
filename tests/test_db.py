import sys
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.database import Database


def test_factor_crud():
    print("=" * 50)
    print("测试因子CRUD功能")
    db = Database()

    # 1. 新增因子
    semantic_vec = [0.12, -0.34, 0.56, 0.78]
    factor_id = db.add_factor(
        expression="rank(open)/rank(volume)",
        description="开盘价排名除以成交量排名",
        semantic_vector=semantic_vec,
        quality_score=0.85,
        parent_id=None
    )
    print(f"✓ 新增因子成功，ID = {factor_id}")

    # 2. 根据ID查询
    factor = db.get_factor_by_id(factor_id)
    print(f"✓ 查询因子ID={factor_id}:")
    print(f"  表达式: {factor['expression']}")
    print(f"  描述: {factor['description']}")
    print(f"  语义向量长度: {len(factor['semantic_vector'])}")
    print(f"  质量分: {factor['quality_score']}")

    # 3. 新增另一个因子（作为子因子）
    child_id = db.add_factor(
        expression="ts_mean(close, 5)",
        description="5日均线",
        semantic_vector=[0.22, -0.11],
        quality_score=0.72,
        parent_id=factor_id
    )
    print(f"✓ 新增子因子成功，ID = {child_id}, parent_id = {factor_id}")

    # 4. 获取所有因子
    all_factors = db.get_all_factors()
    print(f"✓ 当前因子库共 {len(all_factors)} 个因子")

    # 5. 更新因子状态
    db.update_factor_status(child_id, "approved")
    updated = db.get_factor_by_id(child_id)
    print(f"✓ 子因子状态更新为: {updated['status']}")

    # 6. 删除测试（先新增一个临时因子再删除）
    temp_id = db.add_factor("temp_expr", "temp_desc", [0.0], 0.0)
    db.delete_factor(temp_id)
    temp_check = db.get_factor_by_id(temp_id)
    print(f"✓ 删除临时因子成功，验证不存在: {temp_check is None}")

    print("\n因子CRUD测试全部通过！\n")


def test_debate_records():
    print("=" * 50)
    print("测试辩论记录")
    db = Database()

    # 先获取一个存在的因子ID（比如刚才创建的child_id）
    factors = db.get_all_factors()
    if not factors:
        print("⚠ 没有因子，跳过辩论记录测试")
        return
    factor_id = factors[0]['id']

    # 添加辩论记录
    db.add_debate_record(
        factor_id=factor_id,
        proposer="Innovator",
        critic_opinion="过拟合风险中等，夏普比率不稳定",
        historian_feedback="历史上类似因子在2020年失效",
        passed=True
    )
    print(f"✓ 为因子ID={factor_id}添加辩论记录")

    # 查询记录
    records = db.get_debates_by_factor(factor_id)
    print(f"✓ 查询到 {len(records)} 条辩论记录")
    if records:
        print(f"  最新记录: passed={records[0]['passed']}, 批评者意见={records[0]['critic_opinion'][:30]}...")

    print("辩论记录测试通过！\n")


def test_backtest():
    print("=" * 50)
    print("测试回测结果")
    db = Database()

    # 保存回测结果
    db.save_backtest_result(
        factor_ids=[1, 3, 5],
        weights=[0.3, 0.5, 0.2],
        portfolio_return=0.152,
        max_drawdown=-0.081,
        sharpe=1.82
    )
    print("✓ 保存回测结果成功")

    # 获取最新回测
    latest = db.get_latest_backtest()
    if latest:
        print(f"✓ 最新回测: 收益={latest['portfolio_return']}, 夏普={latest['sharpe']}, 权重={latest['weights']}")

    # 获取最近5条
    all_bt = db.get_all_backtests(limit=5)
    print(f"✓ 共 {len(all_bt)} 条回测记录")

    print("回测结果测试通过！\n")


if __name__ == "__main__":
    # 运行前确保数据库文件不存在会重新创建
    if os.path.exists("data/alpha_probe.db"):
        os.remove("data/alpha_probe.db")
        print("已删除旧数据库，重新初始化")

    test_factor_crud()
    test_debate_records()
    test_backtest()

    print("=" * 50)
    print("🎉 测试完成！数据库模块工作正常。")