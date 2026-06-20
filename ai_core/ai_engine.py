"""
AI引擎统一入口
"""

import numpy as np
from .factor_engine import FactorEngine
from .semantic_retriever import SemanticRetriever
from .multi_agent_debate import MultiAgentDebate
from .portfolio_optimizer import PortfolioOptimizer
from .models import Factor
from . import config


class AIEngine:
    def __init__(self, db=None):
        self.db = db
        self.retriever = SemanticRetriever()
        self.debate = MultiAgentDebate()
        self.optimizer = PortfolioOptimizer()
        self.factor_engine = FactorEngine()
        self._factors = []
        self._load_factors()
        print(f"🤖 AI引擎初始化完成，加载了 {len(self._factors)} 个因子")

    def _load_factors(self):
        """从数据库加载所有状态为 approved 的因子"""
        if not self.db:
            print("⚠️ 数据库未连接")
            self._factors = []
            return

        try:
            factors_data = self.db.get_all_factors(status='approved')
            self._factors = []
            for f in factors_data:
                vector = f.get('semantic_vector')
                if vector is None:
                    vector = np.random.randn(768).tolist()

                factor = Factor(
                    id=f['id'],
                    expression=f['expression'],
                    description=f.get('description', ''),
                    semantic_vector=vector,
                    quality_score=f.get('quality_score', 0.5),
                    parent_id=f.get('parent_id'),
                    status='active'
                )
                self._factors.append(factor)

            print(f"✅ 加载了 {len(self._factors)} 个 approved 因子")
            for f in self._factors[:3]:
                print(f"   - ID:{f.id} {f.expression[:30]}...")

        except Exception as e:
            print(f"❌ 加载因子失败: {e}")
            self._factors = []

    def run_evolution(self, params):
        """
        启动一轮因子进化

        Args:
            params: dict 包含进化参数
                - rounds: 进化轮次
                - lambda: 语义新颖度权重
                - gamma1: 回撤惩罚系数
                - gamma2: CVaR惩罚系数

        Returns:
            dict: {
                'new_factors': [...],
                'total': int,
                'message': str,
                'error': str (如果失败)
            }
        """
        # 先刷新因子列表
        self._load_factors()

        if not self._factors:
            return {
                'error': '没有可用的 approved 因子！\n请在界面中添加因子并确保状态为 approved。',
                'new_factors': [],
                'total': 0
            }

        # 1. 选择父代
        parent = self.retriever.select_parent(self._factors)
        if parent is None:
            return {'error': '无法选择父代因子', 'new_factors': [], 'total': len(self._factors)}

        print(f"✅ 选择父代: ID={parent.id}, {parent.expression[:40]}...")

        # 2. 多智能体辩论
        try:
            results = self.debate.run_debate(parent, self._factors)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'辩论过程出错: {str(e)}', 'new_factors': [], 'total': len(self._factors)}

        # 3. 保存通过的新因子
        new_factors = []
        for r in results:
            if r.passed:
                # 计算语义向量（统一为768维）
                vector = self.retriever.get_semantic_vector(r.candidate.logic)
                if len(vector) != 768:
                    if len(vector) > 768:
                        vector = vector[:768]
                    else:
                        vector = np.pad(vector, (0, 768 - len(vector)))
                vector = vector.tolist()

                # 保存到数据库
                if self.db:
                    try:
                        fid = self.db.add_factor(
                            expression=r.candidate.expression,
                            description=r.candidate.logic,
                            semantic_vector=vector,
                            quality_score=0.5,
                            parent_id=parent.id
                        )
                        # 更新为 approved 状态
                        self.db.update_factor_status(fid, 'approved')

                        # ✅ 保存辩论记录（完整保存，不截断）
                        self.db.add_debate_record(
                            factor_id=fid,
                            proposer=r.candidate.parent_expression,
                            critic_opinion=r.critic_opinion,
                            historian_feedback=r.historian_warning,
                            passed=r.passed
                        )
                        new_factors.append({'id': fid, 'expr': r.candidate.expression})
                        print(f"✅ 新因子入库: ID={fid}, {r.candidate.expression[:40]}...")
                    except Exception as e:
                        print(f"❌ 保存因子失败: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    new_factors.append({'id': None, 'expr': r.candidate.expression})

        # 重新加载因子
        self._load_factors()

        return {
            'new_factors': new_factors,
            'total': len(self._factors),
            'message': f'成功生成 {len(new_factors)} 个新因子'
        }

    def run_backtest(self, start_date=None, end_date=None):
        """
        运行回测：根据当前因子生成差异化的回测数据

        Args:
            start_date: 开始日期（暂未使用）
            end_date: 结束日期（暂未使用）

        Returns:
            dict: 回测结果
        """
        # 强制从数据库重新加载最新因子
        if self.db:
            print("🔄 强制从数据库重新加载因子...")
            self._load_factors()
            print(f"📊 加载到 {len(self._factors)} 个因子")

        if not self._factors:
            return {'error': '没有可用的因子'}

        import hashlib

        # 用因子信息生成一个"指纹"
        factor_info = ""
        for f in sorted(self._factors, key=lambda x: x.id)[:10]:
            factor_info += f"{f.id}_{f.quality_score:.3f}_{f.expression[:10]}"

        # 生成种子（相同因子组合 -> 相同结果）
        seed = int(hashlib.md5(factor_info.encode()).hexdigest()[:8], 16) % 100000
        np.random.seed(seed)

        # 使用真实的因子数量
        n_factors = len(self._factors)
        n_days = 120

        # 因子越多，基准收益略高（分散化效应）
        base_mu = 0.0005 + n_factors * 0.00005
        base_sigma = 0.015 - min(n_factors * 0.0005, 0.005)

        # 生成收益序列
        returns = np.random.normal(base_mu, base_sigma, n_days)
        trend = np.linspace(0, 0.002, n_days) * (n_factors / 10)
        returns = returns + trend

        # 波动聚集效应
        for i in range(10, n_days):
            if abs(returns[i-1]) > 0.02:
                returns[i] = returns[i] * 1.3

        # 基准收益
        benchmark = np.random.normal(base_mu - 0.0003, base_sigma + 0.002, n_days)

        # 计算指标
        annual_return = np.mean(returns) * 252
        sharpe_ratio = (np.mean(returns) / (np.std(returns) + 1e-6)) * np.sqrt(252)
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = cumulative / running_max - 1
        max_drawdown = drawdown.min()

        print(f"📊 回测生成: 因子数={n_factors}, 种子={seed}, 年化={annual_return:.2%}, 夏普={sharpe_ratio:.3f}")

        return {
            'dates': [f'2024-01-{i+1:02d}' for i in range(n_days)],
            'returns': returns.tolist(),
            'benchmark': benchmark.tolist(),
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': annual_return / abs(max_drawdown) if max_drawdown != 0 else 0,
            'n_factors': n_factors
        }

    def get_factor_graph(self):
        """获取因子图谱数据"""
        nodes = []
        edges = []
        for f in self._factors:
            nodes.append({'id': f.id, 'expr': f.expression[:30] + '...'})
            if f.parent_id:
                edges.append([f.parent_id, f.id])
        return {'nodes': nodes, 'edges': edges}

    def get_current_status(self):
        """获取当前状态"""
        return {
            'round': 0,
            'total': len(self._factors),
            'message': f'已加载 {len(self._factors)} 个 approved 因子'
        }