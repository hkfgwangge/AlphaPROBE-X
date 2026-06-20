import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network.data_fetcher import DataFetcher

def test_data_fetcher():
    print("=" * 50)
    print("测试 Tushare 数据获取（使用你的 token）")

    fetcher = DataFetcher()  # 直接使用内置 token

    symbols = fetcher.get_a_stock_list(limit=5)
    print(f"股票列表（前5只）: {symbols}")

    if symbols:
        sym = symbols[0]
        df_single = fetcher.get_daily_data(sym, start_date="20240101")
        if df_single is not None:
            print(f"{sym} 数据: {len(df_single)} 条，最新日期 {df_single['date'].max()}")
            print(df_single[['date', 'close', 'volume']].head(3))

    if len(symbols) >= 2:
        panel = fetcher.get_panel_data(symbols=symbols[:2], start_date="20240101")
        if not panel.empty:
            print(f"面板数据形状: {panel.shape}")

    print("\n数据获取测试完成！")

if __name__ == "__main__":
    test_data_fetcher()