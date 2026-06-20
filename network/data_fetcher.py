import tushare as ts
import pandas as pd
import os
import time
import sys
from datetime import datetime

# 将项目根目录添加到路径（确保能导入 advanced.logger）
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from advanced.logger import setup_logger


class DataFetcher:
    def __init__(self, token=None, cache_dir="data/market_cache", max_retries=3, retry_delay_base=1):
        """
        初始化 Tushare 数据获取器
        :param token: Tushare token，若不传则使用内置 token
        :param cache_dir: 缓存目录
        :param max_retries: 网络请求最大重试次数
        :param retry_delay_base: 重试延迟基数（指数退避）
        """
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.retry_delay_base = retry_delay_base
        os.makedirs(cache_dir, exist_ok=True)

        # 设置日志
        self.logger = setup_logger("DataFetcher")

        # 设置 Tushare token
        if token is None:
            token = "6e772c91e56db37eada09cc9b43addf1dd4e5281e934865395206663"  # 你的内置 token
        try:
            ts.set_token(token)
            self.pro = ts.pro_api()
            self.logger.info("Tushare 初始化成功")
        except Exception as e:
            self.logger.error(f"Tushare 初始化失败: {e}")
            raise

    def _retry_request(self, func, *args, **kwargs):
        """
        带重试和指数退避的请求装饰器
        :param func: 要执行的函数（通常是 self.pro.xxx）
        :param args: 位置参数
        :param kwargs: 关键字参数
        :return: 函数执行结果
        """
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                # 执行请求（可以设置超时，但 tushare 未直接支持，此处不强制）
                result = func(*args, **kwargs)
                if attempt > 0:
                    self.logger.info(f"请求成功（尝试 {attempt+1}/{self.max_retries}）")
                return result
            except Exception as e:
                last_exception = e
                wait_time = self.retry_delay_base * (2 ** attempt)  # 指数退避：1s, 2s, 4s
                self.logger.warning(
                    f"请求失败（尝试 {attempt+1}/{self.max_retries}）: {e}，{wait_time:.1f}秒后重试"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait_time)
                else:
                    self.logger.error(f"请求彻底失败: {e}")
                    raise
        # 理论上不会到这里
        raise last_exception

    def get_a_stock_list(self, limit=50):
        """
        获取A股股票列表（沪深两市）
        :param limit: 限制数量
        :return: list of symbol（如 '000001.SZ'）
        """
        try:
            # 使用重试机制获取股票列表
            df = self._retry_request(
                self.pro.stock_basic,
                exchange='',
                list_status='L',
                fields='ts_code,symbol,name'
            )
            if df is None or df.empty:
                self.logger.warning("获取股票列表返回空数据，使用后备列表")
                return ['000001.SZ', '000002.SZ', '600036.SH', '600519.SH', '000858.SZ']

            symbols = df['ts_code'].tolist()[:limit]
            self.logger.info(f"获取到 {len(symbols)} 只股票代码")
            return symbols
        except Exception as e:
            self.logger.error(f"获取股票列表失败: {e}")
            # 返回常用股票作为后备
            return ['000001.SZ', '000002.SZ', '600036.SH', '600519.SH', '000858.SZ']

    def get_daily_data(self, symbol, start_date="20230101", end_date=None):
        """
        获取单只股票日线数据（前复权）
        :param symbol: Tushare 股票代码，如 '000001.SZ'
        :param start_date: 'YYYYMMDD'
        :param end_date: 'YYYYMMDD'
        :return: DataFrame 或 None
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        # 缓存文件命名（替换点号）
        cache_file = os.path.join(self.cache_dir, f"{symbol.replace('.', '_')}_{start_date}_{end_date}.parquet")

        # 1. 尝试从缓存读取
        if os.path.exists(cache_file):
            try:
                df = pd.read_parquet(cache_file)
                self.logger.info(f"从缓存加载 {symbol} 数据，共 {len(df)} 条")
                return df
            except Exception as e:
                self.logger.warning(f"缓存读取失败（将重新获取）: {e}")

        # 2. 网络请求（带重试）
        try:
            df = self._retry_request(
                self.pro.daily,
                ts_code=symbol,
                start_date=start_date,
                end_date=end_date,
                fields='trade_date,open,high,low,close,vol,amount'
            )

            if df is None or df.empty:
                self.logger.warning(f"{symbol} 无数据")
                return None

            # 转换列名和日期
            df.rename(columns={
                'trade_date': 'date',
                'vol': 'volume'
            }, inplace=True)
            df['date'] = pd.to_datetime(df['date'])
            df['symbol'] = symbol

            # 保存缓存
            try:
                df.to_parquet(cache_file)
                self.logger.debug(f"缓存已保存: {cache_file}")
            except Exception as cache_e:
                self.logger.warning(f"缓存写入失败: {cache_e}")

            self.logger.info(f"成功获取 {symbol} 日线数据，共 {len(df)} 条")
            return df

        except Exception as e:
            self.logger.error(f"获取 {symbol} 数据失败: {e}")
            return None

    def get_market_data(self, symbols=None, start_date="20230101", end_date=None):
        """
        批量获取多只股票的数据
        :return: 合并后的DataFrame
        """
        if symbols is None:
            symbols = self.get_a_stock_list(limit=20)
        all_data = []
        for sym in symbols:
            df = self.get_daily_data(sym, start_date, end_date)
            if df is not None:
                all_data.append(df)
            # 避免请求过快（Tushare 免费版有频率限制）
            time.sleep(0.3)
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            self.logger.info(f"批量获取完成，共 {len(combined)} 条数据")
            return combined
        self.logger.warning("批量获取无数据返回")
        return pd.DataFrame()

    def get_panel_data(self, symbols=None, start_date="20230101", end_date=None, price_type='close'):
        """
        返回面板数据格式：行=日期，列=股票代码，值=指定价格类型
        """
        df = self.get_market_data(symbols, start_date, end_date)
        if df.empty:
            return pd.DataFrame()
        pivot = df.pivot_table(index='date', columns='symbol', values=price_type)
        self.logger.info(f"面板数据生成成功，形状: {pivot.shape}")
        return pivot

    def get_industry_info(self):
        """获取行业分类信息（示例）"""
        try:
            df = self._retry_request(self.pro.stock_basic, fields='ts_code,industry')
            return df
        except Exception as e:
            self.logger.error(f"获取行业信息失败: {e}")
            return None