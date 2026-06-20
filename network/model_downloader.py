import os
import requests
from pathlib import Path
from advanced.logger import setup_logger

class ModelDownloader:
    def __init__(self, cache_dir="data/model_cache"):
        self.cache_dir = cache_dir
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("ModelDownloader")

    def download_from_modelscope(self, model_id, local_dir):
        """
        从 ModelScope 下载模型
        :param model_id: 如 'AI-ModelScope/sentence-transformers__paraphrase-multilingual-MiniLM-L12-v2'
        :param local_dir: 本地保存路径
        """
        try:
            from modelscope.hub.snapshot_download import snapshot_download
            self.logger.info(f"开始从 ModelScope 下载 {model_id}...")
            snapshot_download(model_id, cache_dir=self.cache_dir, local_dir=local_dir)
            self.logger.info(f"下载完成: {local_dir}")
            return local_dir
        except ImportError:
            self.logger.warning("未安装 modelscope，尝试使用 Hugging Face...")
            return None
        except Exception as e:
            self.logger.error(f"ModelScope 下载失败: {e}")
            return None

    def download_sentence_transformer(self):
        """下载语义嵌入模型（约 400MB）"""
        model_name = "paraphrase-multilingual-MiniLM-L12-v2"
        cache_path = os.path.join(self.cache_dir, model_name)

        if os.path.exists(cache_path) and os.listdir(cache_path):
            self.logger.info(f"语义模型已存在: {cache_path}")
            return cache_path

        # 尝试 ModelScope（国内）
        try:
            from modelscope.hub.snapshot_download import snapshot_download
            snapshot_download(
                model_id="AI-ModelScope/sentence-transformers__paraphrase-multilingual-MiniLM-L12-v2",
                cache_dir=self.cache_dir,
                local_dir=cache_path
            )
            return cache_path
        except:
            # 回退到 Hugging Face（科学上网）
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(model_name, cache_folder=self.cache_dir)
                model.save(cache_path)
                return cache_path
            except Exception as e:
                self.logger.error(f"语义模型下载失败: {e}")
                return None

    def download_llm(self):
        """下载 Qwen2-1.5B（约 3GB，提示按需下载）"""
        cache_path = os.path.join(self.cache_dir, "qwen2_1.5b")

        if os.path.exists(cache_path) and os.listdir(cache_path):
            self.logger.info(f"LLM 已存在: {cache_path}")
            return cache_path

        self.logger.warning("LLM 文件较大（~3GB），建议手动下载或使用 modelscope")
        # 这里只做检查，不强制下载
        return None

    def check_all_models(self):
        """检查模型是否就绪，供界面显示"""
        sem_path = os.path.join(self.cache_dir, "paraphrase-multilingual-MiniLM-L12-v2")
        llm_path = os.path.join(self.cache_dir, "qwen2_1.5b")
        return {
            "semantic": os.path.exists(sem_path) and os.listdir(sem_path),
            "llm": os.path.exists(llm_path) and os.listdir(llm_path)
        }