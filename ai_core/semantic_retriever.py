"""
语义感知贝叶斯检索器
功能：
1. 将因子描述转换为语义向量（强制 768 维）
2. 计算语义新颖度
3. 贝叶斯综合评分，选择最优父代
"""

import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from .config import SEMANTIC_MODEL_NAME, LAMBDA_NOVELTY, SEMANTIC_SIMILARITY_THRESHOLD
from .models import Factor


class SemanticRetriever:
    """语义感知贝叶斯检索器"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or SEMANTIC_MODEL_NAME
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载语义嵌入模型"""
        try:
            print(f"正在加载语义模型: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            # 测试模型输出维度
            test_vec = self.model.encode("test")
            print(f"✅ 语义模型加载成功，输出维度: {len(test_vec)}")
        except Exception as e:
            print(f"❌ 语义模型加载失败: {e}")
            self.model = None

    def get_semantic_vector(self, text: str) -> np.ndarray:
        """
        获取文本的语义向量，强制统一为 768 维

        Args:
            text: 输入文本（因子描述）

        Returns:
            768维语义向量
        """
        if self.model is not None:
            vec = self.model.encode(text)
            # 强制统一为 768 维
            if len(vec) != 768:
                print(f"⚠️ 向量维度 {len(vec)} -> 统一为 768")
                if len(vec) > 768:
                    vec = vec[:768]
                else:
                    vec = np.pad(vec, (0, 768 - len(vec)))
            return vec
        else:
            return self._hash_vector(text)

    def _hash_vector(self, text: str, dim: int = 768) -> np.ndarray:
        """哈希生成伪向量（备用方案）"""
        import hashlib
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()
        np.random.seed(int.from_bytes(hash_bytes[:4], 'little'))
        return np.random.randn(dim)

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度"""
        # 确保维度一致
        if len(vec1) != len(vec2):
            if len(vec1) > len(vec2):
                vec1 = vec1[:len(vec2)]
            else:
                vec2 = vec2[:len(vec1)]
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0
        return np.dot(vec1, vec2) / (norm1 * norm2)

    def semantic_novelty(self, new_vector: np.ndarray,
                         existing_vectors: List[np.ndarray]) -> float:
        """计算语义新颖度"""
        if not existing_vectors:
            return 1.0

        max_similarity = 0
        for vec in existing_vectors:
            sim = self.cosine_similarity(new_vector, vec)
            if sim > max_similarity:
                max_similarity = sim

        novelty = 1 - max_similarity
        return max(0, min(2, novelty))

    def is_semantically_unique(self, new_vector: np.ndarray,
                                existing_vectors: List[np.ndarray],
                                threshold: float = None) -> bool:
        """判断新因子是否语义独特"""
        threshold = threshold or SEMANTIC_SIMILARITY_THRESHOLD
        if not existing_vectors:
            return True
        for vec in existing_vectors:
            sim = self.cosine_similarity(new_vector, vec)
            if sim > threshold:
                return False
        return True

    def compute_evolution_score(self, factor: Factor,
                                 all_factors: List[Factor]) -> float:
        """计算因子的综合进化潜力评分"""
        prior = factor.quality_score
        existing_vectors = [f.semantic_vector for f in all_factors if f.id != factor.id]
        novelty = self.semantic_novelty(factor.semantic_vector, existing_vectors)
        score = prior * (LAMBDA_NOVELTY * novelty + (1 - LAMBDA_NOVELTY))
        return score

    def select_parent(self, factors: List[Factor]) -> Optional[Factor]:
        """选择最优父代因子"""
        if not factors:
            return None

        best_factor = None
        best_score = -1

        for factor in factors:
            if factor.status != "active":
                continue
            score = self.compute_evolution_score(factor, factors)
            if score > best_score:
                best_score = score
                best_factor = factor

        return best_factor

    def get_most_similar_factors(self, new_factor: Factor,
                                   all_factors: List[Factor],
                                   top_k: int = 5) -> List[tuple]:
        """获取与给定因子最相似的已有因子"""
        similarities = []
        for factor in all_factors:
            if factor.id == new_factor.id:
                continue
            sim = self.cosine_similarity(new_factor.semantic_vector, factor.semantic_vector)
            similarities.append((factor, sim))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]