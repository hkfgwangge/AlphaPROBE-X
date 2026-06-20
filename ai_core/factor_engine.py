"""
因子表达式解析与计算引擎
支持 50+ 操作符，覆盖 WorldQuant 常见 Alpha 因子
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List
import re


class FactorEngine:
    """因子计算引擎 - 支持 50+ 操作符"""

    def __init__(self, market_data: Dict[str, pd.DataFrame] = None):
        """
        初始化因子引擎

        Args:
            market_data: 市场数据字典，包含 close, volume, high, low, open, vwap 等
                        每行是日期，每列是股票代码
        """
        self.data = market_data or {}
        self._setup_operators()

    def _setup_operators(self):
        """设置 50+ 操作符映射表"""
        self.operators = {
            # ==================== 基础运算 ====================
            'add': lambda x, y: x + y,
            'sub': lambda x, y: x - y,
            'mul': lambda x, y: x * y,
            'div': lambda x, y: x / (y + 1e-8),
            'neg': lambda x: -x,
            'abs': lambda x: abs(x),
            'sign': lambda x: np.sign(x),
            'signed_power': lambda x, p: np.sign(x) * (np.abs(x) ** p),

            # ==================== 截面操作 ====================
            'rank': lambda x: x.rank(axis=1, pct=True),
            'zscore': lambda x: (x - x.mean(axis=1)) / (x.std(axis=1) + 1e-8),
            'scale': lambda x: (x - x.mean()) / (x.std() + 1e-8),
            'demean': lambda x: x - x.mean(axis=1),
            'neutralize': lambda x, y: x - x.groupby(y).transform('mean'),  # 中性化

            # ==================== 时序操作 ====================
            'delay': lambda x, d: x.shift(d),
            'ts_sum': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).sum(),
            'ts_mean': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).mean(),
            'ts_std': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).std(),
            'ts_var': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).var(),
            'ts_min': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).min(),
            'ts_max': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).max(),
            'ts_argmax': lambda x, w: x.rolling(window=w).apply(lambda s: s.argmax() if len(s) > 1 else 0),
            'ts_argmin': lambda x, w: x.rolling(window=w).apply(lambda s: s.argmin() if len(s) > 1 else 0),
            'ts_corr': lambda x, y, w: x.rolling(w).corr(y),
            'ts_cov': lambda x, y, w: x.rolling(w).cov(y),
            'ts_skew': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).skew(),
            'ts_kurt': lambda x, w: x.rolling(window=w, min_periods=max(1, int(w//2))).kurt(),
            'ts_quantile': lambda x, w, q: x.rolling(window=w).quantile(q),
            'ts_rank': lambda x, w: x.rolling(window=w).apply(lambda s: s.rank(pct=True).iloc[-1] if len(s) > 1 else 0.5),

            # ==================== 时序百分比/变化 ====================
            'ts_pct_change': lambda x, d: x.pct_change(periods=d),
            'ts_delta': lambda x, d: x.diff(d),
            'ts_decay_linear': lambda x, w: x.rolling(window=w).apply(lambda s: np.dot(s, np.arange(1, len(s)+1)) / (len(s) * (len(s)+1) / 2)),
            'ts_decay_exp': lambda x, w, alpha: x.rolling(window=w).apply(lambda s: np.sum(s * np.exp(-alpha * np.arange(len(s)))) / np.sum(np.exp(-alpha * np.arange(len(s))))),
            'ts_rank_decay': lambda x, w: x.rolling(window=w).apply(lambda s: (s.rank(pct=True) * np.arange(1, len(s)+1)).sum() / np.arange(1, len(s)+1).sum()),

            # ==================== 截面统计 ====================
            'sector_mean': lambda x: x.groupby('sector', axis=1).transform('mean'),  # 需要 sector 信息
            'sector_std': lambda x: x.groupby('sector', axis=1).transform('std'),

            # ==================== 高阶变换 ====================
            'log': lambda x: np.log(x + 1e-8),
            'exp': lambda x: np.exp(x),
            'sqrt': lambda x: np.sqrt(np.abs(x)),
            'square': lambda x: x ** 2,
            'clip': lambda x, minv, maxv: x.clip(minv, maxv),
            'sigmoid': lambda x: 1 / (1 + np.exp(-x)),
            'tanh': lambda x: np.tanh(x),
            'winsorize': lambda x, p: x.clip(x.quantile(p), x.quantile(1-p)),
            'trim': lambda x, p: x[x.between(x.quantile(p), x.quantile(1-p))].fillna(x.median()),

            # ==================== 条件操作 ====================
            'if_else': lambda cond, t, f: np.where(cond, t, f),
            'gt': lambda x, y: x > y,
            'lt': lambda x, y: x < y,
            'eq': lambda x, y: x == y,
            'and_': lambda x, y: x & y,
            'or_': lambda x, y: x | y,
            'not_': lambda x: ~x,

            # ==================== 价格相关 ====================
            'vwap': lambda x, v, w: (x * v).rolling(w).sum() / v.rolling(w).sum(),  # VWAP
            'avg_price': lambda h, l, c: (h + l + c) / 3,
            'hl2': lambda h, l: (h + l) / 2,
            'hlc3': lambda h, l, c: (h + l + c) / 3,
            'ohlc4': lambda o, h, l, c: (o + h + l + c) / 4,
            'atr': lambda h, l, c, w: (h - l).rolling(w).mean(),  # ATR
            'true_range': lambda h, l, c: np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1)))),
            'bollinger_band': lambda x, w, k: (x - x.rolling(w).mean()) / (x.rolling(w).std() * k),
            'rsi': lambda x, w: 100 - 100 / (1 + x.diff().clip(lower=0).rolling(w).mean() / (-x.diff().clip(upper=0)).rolling(w).mean()),

            # ==================== 因子组合 ====================
            'product': lambda *args: np.prod(args, axis=0) if len(args) > 1 else args[0],
            'sum_': lambda *args: np.sum(args, axis=0) if len(args) > 1 else args[0],
            'max_': lambda *args: np.max(args, axis=0) if len(args) > 1 else args[0],
            'min_': lambda *args: np.min(args, axis=0) if len(args) > 1 else args[0],
            'mean_': lambda *args: np.mean(args, axis=0) if len(args) > 1 else args[0],

            # ==================== 数据字段 ====================
            'close': self._get_data('close'),
            'open': self._get_data('open'),
            'high': self._get_data('high'),
            'low': self._get_data('low'),
            'volume': self._get_data('volume'),
            'vwap_field': self._get_data('vwap'),
            'amount': self._get_data('amount'),
            'turnover': self._get_data('turnover'),
        }

    def _get_data(self, key: str):
        """获取数据字段"""
        def _get():
            if key in self.data:
                return self.data[key]
            else:
                raise KeyError(f"数据字段 {key} 不存在，可用字段: {list(self.data.keys())}")
        return _get

    def compute(self, expression: str) -> pd.DataFrame:
        """
        计算因子值

        Args:
            expression: 因子表达式字符串

        Returns:
            DataFrame: 每只股票的因子得分，index为日期，columns为股票代码
        """
        if not self.data:
            raise ValueError("未加载市场数据，请先调用 load_data()")

        self._validate_expression(expression)

        allowed_names = {**self.operators, **self.data}

        try:
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return result
        except Exception as e:
            raise ValueError(f"因子计算失败: {expression}, 错误: {e}")

    def _validate_expression(self, expression: str):
        """验证表达式安全性"""
        dangerous_patterns = [
            r'__', r'import', r'exec', r'eval', r'compile',
            r'open', r'file', r'input', r'raw_input'
        ]
        for pattern in dangerous_patterns:
            if re.search(pattern, expression, re.IGNORECASE):
                raise ValueError(f"表达式包含危险字符: {pattern}")

    def compute_ic(self, factor_values: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
        """计算信息系数（IC）"""
        ic_series = []
        for date in factor_values.index:
            if date in returns.index:
                f = factor_values.loc[date]
                r = returns.loc[date]
                valid = ~(f.isna() | r.isna())
                if valid.sum() > 10:
                    ic = f[valid].corr(r[valid])
                    ic_series.append(ic)
                else:
                    ic_series.append(np.nan)
            else:
                ic_series.append(np.nan)
        return pd.Series(ic_series, index=factor_values.index)

    def compute_factor_return(self, factor_values: pd.DataFrame,
                              stock_returns: pd.DataFrame,
                              top_pct: float = 0.2) -> pd.Series:
        """计算因子多头组合收益"""
        portfolio_returns = []
        for date in factor_values.index:
            if date not in stock_returns.index:
                portfolio_returns.append(np.nan)
                continue
            f = factor_values.loc[date].dropna()
            if len(f) == 0:
                portfolio_returns.append(np.nan)
                continue
            n_select = max(1, int(len(f) * top_pct))
            selected = f.nlargest(n_select).index
            ret = stock_returns.loc[date, selected].mean()
            portfolio_returns.append(ret)
        return pd.Series(portfolio_returns, index=factor_values.index)

    def load_market_data(self, data: Dict[str, pd.DataFrame]):
        """加载市场数据"""
        self.data = data
        self._setup_operators()

    def load_from_akshare(self, symbol: str, start_date: str, end_date: str):
        """从 akshare 加载真实 A 股数据"""
        try:
            import akshare as ak
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
            df['date'] = pd.to_datetime(df['日期'])
            df.set_index('date', inplace=True)

            self.data['close'] = df['收盘'].to_frame(symbol)
            self.data['volume'] = df['成交量'].to_frame(symbol)
            self.data['high'] = df['最高'].to_frame(symbol)
            self.data['low'] = df['最低'].to_frame(symbol)
            self.data['open'] = df['开盘'].to_frame(symbol)
            self.data['amount'] = df['成交额'].to_frame(symbol)
            self.data['turnover'] = df['换手率'].to_frame(symbol)
            if 'vwap' not in self.data:
                self.data['vwap'] = df['成交额'] / df['成交量']
            self._setup_operators()
            return True
        except Exception as e:
            print(f"加载数据失败: {e}")
            return False


# ==================== WorldQuant 常见 Alpha 因子示例 ====================
# 以下是一些经典的 Alpha 表达式示例，可以直接在系统中使用

ALPHA_EXAMPLES = [
    # 价格动量类
    ("close / delay(close, 20) - 1", "20日收益率"),
    ("rank(close / delay(close, 20))", "20日收益率排名"),
    ("ts_mean(close, 5) / ts_mean(close, 20) - 1", "5日/20日均线比值"),
    ("delay(close, 1) / close - 1", "隔日收益率"),
    ("ts_sum(close - delay(close, 1), 5)", "5日累计涨跌幅"),

    # 成交量类
    ("rank(ts_mean(volume, 20))", "20日均量排名"),
    ("volume / ts_mean(volume, 20)", "成交量相对均量"),
    ("rank(volume) / rank(ts_mean(volume, 20))", "成交量相对均量排名比"),
    ("ts_std(volume, 20) / ts_mean(volume, 20)", "成交量变异系数"),
    ("rank(ts_std(volume, 20)) / rank(ts_mean(volume, 20))", "成交量变异系数排名比"),

    # 波动率类
    ("ts_std(close, 20) / ts_mean(close, 20)", "价格波动率"),
    ("rank(ts_std(close, 20)) / rank(ts_mean(close, 20))", "波动率排名比"),
    ("ts_std(volume, 20)", "成交量波动率"),
    ("high / low - 1", "日内振幅"),
    ("ts_max(high, 10) / ts_min(low, 10) - 1", "10日最大振幅"),

    # 价量结合类
    ("close * volume", "成交额（近似）"),
    ("rank(close) * rank(volume)", "价量排名乘积"),
    ("rank(close * volume)", "成交额排名"),
    ("close / ts_mean(vwap_field, 20)", "价格相对VWAP"),
    ("rank(close / ts_mean(vwap_field, 20))", "价格相对VWAP排名"),

    # 资金流类
    ("close * volume / ts_mean(close * volume, 20) - 1", "成交额偏离"),
    ("rank(close * volume) / rank(ts_mean(close * volume, 20))", "成交额偏离排名比"),
    ("(close - open) * volume", "资金净流入（近似）"),
    ("(close - open) * volume / ts_mean(volume, 20)", "资金流入强度"),

    # 均值回归类
    ("close - ts_mean(close, 20)", "价格相对均线偏离"),
    ("rank(close) - rank(ts_mean(close, 20))", "价格相对均线偏离排名"),
    ("close / ts_mean(close, 5) - 1", "相对5日均线偏离"),
    ("(close - ts_mean(close, 20)) / ts_std(close, 20)", "布林带位置"),
    ("rank(ts_std(close, 20))", "波动率排名"),

    # 动量和反转类
    ("sign(close - delay(close, 5))", "5日涨跌方向"),
    ("ts_sum(close > delay(close, 1), 10)", "10日上涨天数"),
    ("ts_sum(close < delay(close, 1), 10)", "10日下跌天数"),
    ("ts_sum(close > delay(close, 1), 10) / 10", "10日上涨频率"),
    ("rank(close) / rank(ts_std(close, 20))", "价格排名/波动率排名"),

    # 高阶组合
    ("rank(ts_mean(volume, 5)) * rank(close / delay(close, 5) - 1)", "量价动量组合"),
    ("rank(ts_std(close, 20)) / rank(ts_mean(volume, 20))", "波动/量比"),
    ("rank(close / delay(close, 20) - 1) * rank(close / delay(close, 5) - 1)", "双重动量"),
    ("rank(ts_mean(close, 5)) / rank(ts_mean(close, 20))", "均线乖离"),
    ("rank(ts_sum(close > delay(close, 1), 10))", "上涨频率排名"),
    ("rank(ts_std(close, 20)) * rank(ts_mean(volume, 20))", "波动×量排名"),
    ("rank(close / delay(close, 10) - 1) * rank(volume / delay(volume, 10) - 1)", "量价协同"),
    ("rank(ts_corr(close, volume, 20))", "量价相关性排名"),
    ("rank(ts_mean(close, 5)) - rank(ts_mean(close, 20))", "均线差排名"),
    ("rank(ts_std(close, 20)) + rank(ts_std(volume, 20))", "波动率加总"),
    ("rank(ts_max(close, 10) / delay(close, 10) - 1)", "10日最大涨幅排名"),
    ("rank(ts_min(close, 10) / delay(close, 10) - 1)", "10日最大跌幅排名"),
    ("rank(close) * rank(ts_mean(volume, 5))", "价格×量排名"),
    ("rank(ts_mean(close, 5)) / rank(ts_std(close, 20))", "均线/波动率排名比"),
    ("rank(ts_sum(volume, 20) / ts_sum(volume, 60))", "成交量相对变化排名"),
]

if __name__ == "__main__":
    # 测试代码
    dates = pd.date_range('2024-01-01', periods=100)
    stocks = [f'stock_{i}' for i in range(10)]

    test_data = {
        'close': pd.DataFrame(np.random.randn(100, 10).cumsum() + 100, index=dates, columns=stocks),
        'volume': pd.DataFrame(np.random.randint(1000, 10000, (100, 10)), index=dates, columns=stocks),
        'high': pd.DataFrame(np.random.randn(100, 10).cumsum() + 102, index=dates, columns=stocks),
        'low': pd.DataFrame(np.random.randn(100, 10).cumsum() + 98, index=dates, columns=stocks),
        'open': pd.DataFrame(np.random.randn(100, 10).cumsum() + 101, index=dates, columns=stocks),
        'vwap': pd.DataFrame(np.random.randn(100, 10).cumsum() + 100, index=dates, columns=stocks),
    }

    engine = FactorEngine(test_data)

    # 测试几个示例因子
    test_expressions = [
        "rank(ts_mean(volume, 20))",
        "close / delay(close, 20) - 1",
        "rank(close) * rank(volume)",
        "ts_std(close, 20) / ts_mean(close, 20)",
        "rank(ts_mean(volume, 20)) * rank(close / delay(close, 20) - 1)"
    ]

    for expr in test_expressions:
        try:
            result = engine.compute(expr)
            print(f"✅ {expr[:30]}... -> {result.shape}")
        except Exception as e:
            print(f"❌ {expr} -> {e}")

    print("\n可用操作符数量:", len(engine.operators))
    print("WorldQuant 示例因子数量:", len(ALPHA_EXAMPLES))