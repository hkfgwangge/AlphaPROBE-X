import logging
import os
from datetime import datetime

LOG_DIR = "logs"

def setup_logger(name, log_file=None):
    """
    配置日志记录器
    :param name: 模块名称，如 'Database', 'DataFetcher'
    :param log_file: 自定义日志文件名，默认自动生成
    :return: logger 实例
    """
    # 确保日志目录存在
    os.makedirs(LOG_DIR, exist_ok=True)

    # 默认日志文件名（按日期）
    if log_file is None:
        log_file = f"{datetime.now().strftime('%Y%m%d')}.log"
    log_path = os.path.join(LOG_DIR, log_file)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # 避免重复添加 Handler
    if not logger.handlers:
        # 文件处理器（记录所有级别）
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)

        # 控制台处理器（只显示 INFO 及以上）
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # 设置格式
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger