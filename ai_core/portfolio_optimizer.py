"""
组合优化器
功能：
1. 计算因子组合的最优权重（最大化夏普比率）
2. 计算组合评价指标（年化收益、最大回撤、夏普比率、卡玛比率、CVaR）
3. 带下行风险惩罚的效用函数优化
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds
from typing import Dict, Any, Optional, List, Tuple
from .config import RISK_FREE_RATE, MAX_SINGLE_WEIGHT

class PortfolioOptimizer:
    """组合优化器"""

    def __init__(self, risk_free_rate: float = 0.02):
        """
        初始化组合优化器

        Args:
            risk_free_rate: 无风险利率（年化），默认2%
        """
        self.risk_free_rate = risk_free_rate

    def compute_returns(self, factor_values: pd.DataFrame,
                        stock_returns: pd.DataFrame,
                        top_pct: float = 0.2) -> pd.Series:
        """
        计算因子的历史组合收益
        """
        portfolio_returns = []
        common_dates = factor_values.index.intersection(stock_returns.index)

        for date in common_dates:
            f = factor_values.loc[date].dropna()
            if len(f) == 0:
                portfolio_returns.append(np.nan)
                continue

            n_select = max(1, int(len(f) * top_pct))
            selected = f.nlargest(n_select).index

            ret = stock_returns.loc[date, selected].mean()
            portfolio_returns.append(ret)

        return pd.Series(portfolio_returns, index=common_dates)

    def compute_metrics(self, returns: pd.Series, periods_per_year: int = 252) -> Dict[str, float]:
        """计算组合评价指标"""
        returns = returns.dropna()
        if len(returns) < 10:
            return {
                "annual_return": 0,
                "annual_volatility": 0,
                "sharpe_ratio": 0,
                "max_drawdown": 0,
                "calmar_ratio": 0,
                "cvar_95": 0,
                "win_rate": 0,
                "total_return": 0
            }

        # 年化收益
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1

        # 年化波动率
        annual_volatility = returns.std() * np.sqrt(periods_per_year)

        # 夏普比率
        excess_returns = returns - self.risk_free_rate / periods_per_year
        sharpe_ratio = (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year) if excess_returns.std() > 0 else 0

        # 最大回撤
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        # 卡玛比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # 条件风险价值（95%）
        cvar_95 = returns[returns <= returns.quantile(0.05)].mean()

        # 胜率
        win_rate = (returns > 0).sum() / len(returns)

        return {
            "annual_return": annual_return,
            "annual_volatility": annual_volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "calmar_ratio": calmar_ratio,
            "cvar_95": cvar_95,
            "win_rate": win_rate,
            "total_return": total_return
        }

    def optimize_sharpe(self, factor_returns: pd.DataFrame) -> np.ndarray:
        """最大化夏普比率（传统方法）"""
        factor_returns = factor_returns.dropna()
        if len(factor_returns) < 10:
            return np.ones(len(factor_returns.columns)) / len(factor_returns.columns)

        mean_returns = factor_returns.mean()
        cov_matrix = factor_returns.cov()
        n_factors = len(factor_returns.columns)

        def neg_sharpe(weights):
            port_return = np.dot(weights, mean_returns)
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return -(port_return / port_vol) if port_vol > 0 else -10

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = Bounds(0, 1)
        init_weights = np.ones(n_factors) / n_factors

        result = minimize(
            neg_sharpe,
            init_weights,
            bounds=bounds,
            constraints=constraints,
            method='SLSQP',
            options={'maxiter': 1000, 'ftol': 1e-6}
        )

        if result.success:
            return result.x
        else:
            return init_weights

    def optimize_with_risk_penalty(self, factor_returns: pd.DataFrame,
                                    gamma1: float = 0.5,
                                    gamma2: float = 0.3) -> np.ndarray:
        """
        带下行风险惩罚的组合优化
        效用函数 = 夏普比率 - gamma1 × 最大回撤 - gamma2 × CVaR
        """
        factor_returns = factor_returns.dropna()
        if len(factor_returns) < 10:
            return np.ones(len(factor_returns.columns)) / len(factor_returns.columns)

        mean_returns = factor_returns.mean()
        cov_matrix = factor_returns.cov()
        n_factors = len(factor_returns.columns)

        # 将因子收益转换为 numpy 数组以便快速计算
        returns_array = factor_returns.values

        def utility(weights):
            # 计算组合收益
            port_returns = np.dot(returns_array, weights)

            # 夏普比率
            port_mean = np.dot(weights, mean_returns)
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            sharpe = (port_mean / port_vol) * np.sqrt(252) if port_vol > 0 else 0

            # 最大回撤 - 使用 numpy 计算
            cumulative = (1 + port_returns).cumprod()
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max
            max_dd = abs(np.min(drawdown)) if len(drawdown) > 0 else 0

            # CVaR (95%)
            sorted_returns = np.sort(port_returns)
            cvar_index = max(1, int(len(sorted_returns) * 0.05))
            cvar = np.mean(sorted_returns[:cvar_index])

            # 效用函数（负号用于最小化）
            utility_value = sharpe - gamma1 * max_dd - gamma2 * abs(cvar)
            return -utility_value

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = Bounds(0, 1)
        init_weights = np.ones(n_factors) / n_factors

        result = minimize(
            utility,
            init_weights,
            bounds=bounds,
            constraints=constraints,
            method='SLSQP',
            options={'maxiter': 1000, 'ftol': 1e-6}
        )

        if result.success:
            return result.x
        else:
            return init_weights

    def evaluate_portfolio(self, factor_returns: pd.DataFrame,
                           weights: Optional[np.ndarray] = None) -> Dict[str, float]:
        """评估组合表现"""
        factor_returns = factor_returns.dropna()
        if weights is None:
            weights = np.ones(len(factor_returns.columns)) / len(factor_returns.columns)

        port_returns = np.dot(factor_returns, weights)
        return self.compute_metrics(pd.Series(port_returns, index=factor_returns.index))

    def get_factor_summary(self, factor_returns: pd.DataFrame) -> pd.DataFrame:
        """获取各因子单独表现的汇总表"""
        summary = []
        for col in factor_returns.columns:
            metrics = self.compute_metrics(factor_returns[col])
            metrics['factor'] = col
            summary.append(metrics)

        return pd.DataFrame(summary)


# ============ 测试代码 ============
if __name__ == "__main__":
    print("=" * 50)
    print("组合优化器测试")
    print("=" * 50)

    # 生成模拟因子收益数据
    np.random.seed(42)
    n_days = 500
    n_factors = 5

    # 生成带相关性的收益数据
    returns = []
    for i in range(n_factors):
        mu = np.random.uniform(0.0001, 0.0005)
        sigma = np.random.uniform(0.005, 0.015)
        ret = np.random.normal(mu, sigma, n_days)
        returns.append(ret)

    returns = np.array(returns).T
    common = np.random.normal(0.0001, 0.005, n_days)
    for i in range(n_factors):
        returns[:, i] += common * np.random.uniform(0.2, 0.5)

    factor_returns = pd.DataFrame(returns, columns=[f'Factor_{i}' for i in range(n_factors)])

    print(f"因子收益数据形状: {factor_returns.shape}")
    print(f"因子列表: {list(factor_returns.columns)}")

    optimizer = PortfolioOptimizer(risk_free_rate=0.02)

    # 1. 传统夏普优化
    print("\n" + "-" * 30)
    print("1. 传统夏普优化")
    weights_sharpe = optimizer.optimize_sharpe(factor_returns)
    print(f"最优权重: {weights_sharpe}")

    metrics_sharpe = optimizer.evaluate_portfolio(factor_returns, weights_sharpe)
    print(f"夏普比率: {metrics_sharpe['sharpe_ratio']:.3f}")
    print(f"最大回撤: {metrics_sharpe['max_drawdown']:.2%}")
    print(f"年化收益: {metrics_sharpe['annual_return']:.2%}")

    # 2. 带风险惩罚的优化
    print("\n" + "-" * 30)
    print("2. 带下行风险惩罚优化 (γ1=0.5, γ2=0.3)")
    weights_penalty = optimizer.optimize_with_risk_penalty(factor_returns, gamma1=0.5, gamma2=0.3)
    print(f"最优权重: {weights_penalty}")

    metrics_penalty = optimizer.evaluate_portfolio(factor_returns, weights_penalty)
    print(f"夏普比率: {metrics_penalty['sharpe_ratio']:.3f}")
    print(f"最大回撤: {metrics_penalty['max_drawdown']:.2%}")
    print(f"年化收益: {metrics_penalty['annual_return']:.2%}")

    # 3. 等权基准
    print("\n" + "-" * 30)
    print("3. 等权基准")
    weights_equal = np.ones(n_factors) / n_factors
    metrics_equal = optimizer.evaluate_portfolio(factor_returns, weights_equal)
    print(f"夏普比率: {metrics_equal['sharpe_ratio']:.3f}")
    print(f"最大回撤: {metrics_equal['max_drawdown']:.2%}")
    print(f"年化收益: {metrics_equal['annual_return']:.2%}")

    # 4. 因子汇总
    print("\n" + "-" * 30)
    print("4. 各因子单独表现")
    summary = optimizer.get_factor_summary(factor_returns)
    print(summary[['factor', 'annual_return', 'sharpe_ratio', 'max_drawdown']].to_string(index=False))

    print("\n" + "=" * 50)
    print("组合优化器测试完成！")