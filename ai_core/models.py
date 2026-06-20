"""
数据模型定义：因子、用户、辩论记录等数据结构
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import numpy as np


@dataclass
class Factor:
    """因子数据结构"""
    id: Optional[int]
    expression: str  # 数学表达式
    description: str  # 经济意图描述（50字以内）
    semantic_vector: np.ndarray  # 768维语义向量
    quality_score: float  # 历史质量得分（0-1）
    parent_id: Optional[int]  # 父代因子ID
    status: str = "active"  # active/deprecated

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，用于数据库存储"""
        import pickle
        return {
            "id": self.id,
            "expression": self.expression,
            "description": self.description,
            "semantic_vector": pickle.dumps(self.semantic_vector),
            "quality_score": self.quality_score,
            "parent_id": self.parent_id,
            "status": self.status
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Factor":
        """从字典创建因子对象"""
        import pickle
        return cls(
            id=data.get("id"),
            expression=data["expression"],
            description=data["description"],
            semantic_vector=pickle.loads(data["semantic_vector"]) if isinstance(data["semantic_vector"], bytes) else
            data["semantic_vector"],
            quality_score=data["quality_score"],
            parent_id=data.get("parent_id"),
            status=data.get("status", "active")
        )


@dataclass
class Candidate:
    """候选因子（辩论中的中间产物）"""
    expression: str
    logic: str  # 经济逻辑说明
    parent_expression: str  # 父代因子表达式

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "logic": self.logic,
            "parent_expression": self.parent_expression
        }


@dataclass
class DebateResult:
    """辩论结果"""
    candidate: Candidate
    passed: bool
    critic_opinion: str  # 批判者意见
    historian_warning: str  # 历史学家警告
    final_verdict: str  # 最终判定理由

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "passed": self.passed,
            "critic_opinion": self.critic_opinion,
            "historian_warning": self.historian_warning,
            "final_verdict": self.final_verdict
        }


@dataclass
class BacktestResult:
    """回测结果"""
    dates: List[str]
    portfolio_returns: List[float]
    benchmark_returns: List[float]
    annual_return: float
    max_drawdown: float
    sharpe_ratio: float
    calmar_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dates": self.dates,
            "portfolio_returns": self.portfolio_returns,
            "benchmark_returns": self.benchmark_returns,
            "annual_return": self.annual_return,
            "max_drawdown": self.max_drawdown,
            "sharpe_ratio": self.sharpe_ratio,
            "calmar_ratio": self.calmar_ratio
        }