"""
多智能体辩论系统
使用DeepSeek API实现三个智能体：
1. 创新者(Innovator): 生成候选因子
2. 批判者(Critic): 评估风险和过拟合
3. 历史学家(Historian): 检索历史失败案例
"""

import json
import re
import requests
from typing import List, Dict, Any, Optional

from .config import DEEPSEEK_API_KEY, DEEPSEEK_API_URL, DEEPSEEK_MODEL
from .models import Factor, Candidate, DebateResult
from .semantic_retriever import SemanticRetriever


class DeepSeekClient:
    """DeepSeek API客户端（使用 OpenAI SDK）"""

    def __init__(self, api_key: str = None, api_url: str = None, model: str = None):
        self.api_key = api_key or DEEPSEEK_API_KEY
        self.api_url = api_url or "https://api.deepseek.com/v1"
        self.model = model or DEEPSEEK_MODEL

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """
        调用DeepSeek API
        """
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_url
            )

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2048,
                temperature=temperature
            )

            content = response.choices[0].message.content
            print(f"📝 API 返回内容长度: {len(content)}")
            return content

        except ImportError:
            print("❌ openai 库未安装，请运行: pip install openai")
            return self._get_mock_response(messages)
        except Exception as e:
            print(f"❌ API 调用失败: {e}")
            return self._get_mock_response(messages)

    def _get_mock_response(self, messages: List[Dict[str, str]]) -> str:
        """备用模拟响应"""
        last_message = messages[-1]["content"] if messages else ""

        if "创新" in last_message or "候选" in last_message:
            return """
候选1
表达式：rank(ts_mean(volume, 20)) * rank(close)
逻辑：成交量与价格的动量组合

候选2
表达式：rank(ts_std(close, 20)) / rank(ts_mean(close, 20))
逻辑：波动率与均值的比值，衡量价格稳定性
"""
        elif "批判" in last_message or "审核" in last_message:
            return """
【过拟合风险评估】
该因子使用了2个时序函数，参数窗口分别为20，过拟合风险中等。
训练集前后段IC偏差约18%，在可接受范围内。

【逻辑合理性】
逻辑合理，成交量与价格的动量组合在经济上有依据，
符合量价配合的基本原理。

【交易可行性】
因子换手率约80%，交易可行，无未来函数问题。

【综合判定】
有条件通过
理由：在下跌市场中应降低该因子权重，或搭配防御性因子使用
"""
        elif "历史" in last_message:
            return """
【失效模式总结】
1. 此类因子在下跌市中IC容易转负
2. 平均有效期为6-9个月
3. 换手率较高，会侵蚀实际收益

【预警建议】
1. 建议在下跌市中降低权重或暂停使用
2. 建议搭配低换手因子分散风险
3. 建议每月重新评估因子表现

【风险评级】
中
"""
        else:
            return "分析完成，未发现明显问题"


class MultiAgentDebate:
    """多智能体辩论系统"""

    def __init__(self, api_key: str = None):
        """
        初始化多智能体系统

        Args:
            api_key: DeepSeek API密钥
        """
        self.llm = DeepSeekClient(api_key)
        self.retriever = SemanticRetriever()

    def _parse_candidates(self, response: str, parent_expression: str) -> List[Candidate]:
        """
        解析LLM返回的候选因子

        Args:
            response: LLM响应文本
            parent_expression: 父代因子表达式

        Returns:
            候选因子列表
        """
        candidates = []

        # 正则匹配：候选X 表达式：xxx 逻辑：xxx
        pattern = r'候选\d+\s*[：:]\s*表达式[：:]\s*([^\n]+)\s*逻辑[：:]\s*([^\n]+)'
        matches = re.findall(pattern, response, re.IGNORECASE)

        for expr, logic in matches:
            expr = expr.strip()
            logic = logic.strip()
            expr = re.sub(r'[{}]', '', expr)
            logic = re.sub(r'[{}]', '', logic)

            if expr and len(expr) <= 40:
                candidates.append(Candidate(
                    expression=expr,
                    logic=logic,
                    parent_expression=parent_expression
                ))

        # 如果没有匹配到，尝试另一种格式
        if not candidates:
            lines = response.strip().split('\n')
            current_expr = None
            current_logic = None

            for line in lines:
                if '表达式' in line or 'expression' in line.lower():
                    current_expr = line.split('：')[-1].split(':')[-1].strip()
                elif '逻辑' in line or 'logic' in line.lower():
                    current_logic = line.split('：')[-1].split(':')[-1].strip()
                    if current_expr and current_logic:
                        candidates.append(Candidate(
                            expression=current_expr,
                            logic=current_logic,
                            parent_expression=parent_expression
                        ))
                        current_expr = None
                        current_logic = None

        return candidates

    def innovator_propose(self, parent_factor: Factor) -> List[Candidate]:
        """
        智能体1：创新者
        基于父代因子生成候选变异
        """
        prompt = f"""你是一个量化因子创新专家，擅长从现有因子中衍生出更优的变体。

当前父代因子：
- 表达式：{parent_factor.expression}
- 经济意图：{parent_factor.description}

请提出3个创新变异方向，每个方向需包含：
1. 候选表达式（使用支持的操作符：add/sub/mul/div, rank, delay, ts_mean/ts_std/ts_sum, corr）
2. 经济逻辑说明（一句话解释为什么这个变异可能有效）

变异策略参考：
- 参数调整（改变窗口期）
- 操作符替换（均值→标准差）
- 多因子叠加（加法/乘法组合）
- 变换叠加（rank、scale等）

注意：
- 表达式长度不超过40个字符
- 避免过于复杂的嵌套
- 每个变异的逻辑要自洽

请严格按照以下格式输出：

候选1
表达式：[表达式]
逻辑：[逻辑说明]

候选2
表达式：[表达式]
逻辑：[逻辑说明]

候选3
表达式：[表达式]
逻辑：[逻辑说明]"""

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.chat(messages, temperature=0.8)

        candidates = self._parse_candidates(response, parent_factor.expression)

        if not candidates:
            candidates = [
                Candidate(
                    expression=f"rank({parent_factor.expression})",
                    logic="添加排名变换，增强稳定性",
                    parent_expression=parent_factor.expression
                )
            ]

        return candidates

    def critic_review(self, candidate: Candidate) -> Dict[str, Any]:
        """
        智能体2：批判者
        评估候选因子的风险和可行性，返回详细审核意见
        """
        prompt = f"""你是一个严格的养老基金风控经理，负责审核量化因子。

待审核因子：
- 表达式：{candidate.expression}
- 父代因子：{candidate.parent_expression}
- 创新者逻辑：{candidate.logic}

请从以下维度详细评估：

1. 过拟合风险：该表达式是否有过多参数？训练集前后段表现是否一致？
2. 逻辑合理性：经济逻辑是否站得住脚？
3. 交易可行性：换手率是否过高？是否有未来函数？

请输出详细的审核意见，包含具体理由和判定结果（通过/有条件通过/否决）。"""

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.chat(messages, temperature=0.3)

        print(f"📝 批判者返回 (长度={len(response)}):")
        print(response[:300] + "..." if len(response) > 300 else response)
        print("-" * 40)

        # 解析判定结果
        result = {
            "verdict": "有条件通过",
            "reason": response,
            "risk_level": "中"
        }

        if "否决" in response:
            result["verdict"] = "否决"
            result["risk_level"] = "高"
        elif "通过" in response and "有条件" not in response:
            result["verdict"] = "通过"
            result["risk_level"] = "低"

        return result

    def historian_search(self, candidate: Candidate,
                         existing_factors: List[Factor]) -> Dict[str, Any]:
        """
        智能体3：历史学家
        检索语义相似的失败案例并总结教训，返回完整的反馈意见
        """
        # 获取候选因子的语义向量
        candidate_vector = self.retriever.get_semantic_vector(candidate.logic)

        # 查找语义相似的已有因子
        similar_factors = []
        for factor in existing_factors:
            sim = self.retriever.cosine_similarity(candidate_vector, factor.semantic_vector)
            if sim > 0.7:
                similar_factors.append({
                    "expression": factor.expression,
                    "description": factor.description,
                    "quality_score": factor.quality_score,
                    "similarity": sim
                })

        if not similar_factors:
            return {
                "has_warning": False,
                "warning_level": "none",
                "message": "未发现语义相似的失败案例，该因子具有一定新颖性。",
                "similar_factors": []
            }

        # 构建提示词让LLM总结
        similar_info = "\n".join([
            f"- 因子: {sf['expression']}, 相似度: {sf['similarity']:.2f}, 质量分: {sf['quality_score']:.2f}"
            for sf in similar_factors[:5]
        ])

        prompt = f"""你是量化研究的历史学家，负责检索历史上的失败教训。

发现以下语义相似的已有因子：
{similar_info}

请总结：
1. 这类因子的共性失效模式
2. 对该候选因子的具体预警建议
3. 给出风险评级（高/中/低）

请输出详细的反馈意见。"""

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.chat(messages, temperature=0.3)

        print(f"📝 历史学家返回 (长度={len(response)}):")
        print(response[:300] + "..." if len(response) > 300 else response)
        print("-" * 40)

        # 解析风险评级
        risk_level = "中"
        if "高风险" in response or "风险评级：高" in response:
            risk_level = "高"
        elif "低风险" in response or "风险评级：低" in response:
            risk_level = "低"

        has_warning = risk_level == "高" or len(similar_factors) > 3

        return {
            "has_warning": has_warning,
            "warning_level": risk_level,
            "message": response,
            "similar_factors": similar_factors[:5]
        }

    def run_debate(self, parent_factor: Factor,
                   existing_factors: List[Factor]) -> List[DebateResult]:
        """
        运行完整辩论流程
        """
        print(f"\n{'='*50}")
        print(f"开始辩论 - 父代因子: {parent_factor.expression[:50]}")
        print(f"{'='*50}")

        # 1. 创新者生成候选
        print("\n[创新者] 正在生成候选因子...")
        candidates = self.innovator_propose(parent_factor)
        print(f"[创新者] 生成了 {len(candidates)} 个候选因子")

        results = []

        for i, candidate in enumerate(candidates):
            print(f"\n--- 审查候选 {i+1}/{len(candidates)} ---")
            print(f"表达式: {candidate.expression}")
            print(f"逻辑: {candidate.logic}")

            # 批判者审查
            print("[批判者] 正在评估...")
            critic_result = self.critic_review(candidate)
            print(f"[批判者] 判定: {critic_result.get('verdict', '未知')}")
            print(f"[批判者] 返回内容长度: {len(critic_result.get('reason', ''))}")

            # 历史学家检索
            print("[历史学家] 正在检索历史案例...")
            historian_result = self.historian_search(candidate, existing_factors)
            print(f"[历史学家] 预警等级: {historian_result.get('warning_level', '未知')}")
            print(f"[历史学家] 返回内容长度: {len(historian_result.get('message', ''))}")

            # 综合判定
            passed = (critic_result.get('verdict') != "否决" and
                     historian_result.get('warning_level') != "高")

            # 打印最终存储的内容
            critic_text = critic_result.get('reason', '无批判者意见')
            historian_text = historian_result.get('message', '无历史学家反馈')

            print(f"📝 最终存储的批判者内容长度: {len(critic_text)}")
            print(f"📝 最终存储的历史学家内容长度: {len(historian_text)}")

            results.append(DebateResult(
                candidate=candidate,
                passed=passed,
                critic_opinion=critic_text,
                historian_warning=historian_text,
                final_verdict=f"批判者: {critic_result.get('verdict')}, 历史学家: {historian_result.get('warning_level')}级预警"
            ))

            status = "✅ 通过" if passed else "❌ 未通过"
            print(f"[结果] {status}")

        passed_count = sum(1 for r in results if r.passed)
        print(f"\n{'='*50}")
        print(f"辩论完成！通过: {passed_count}/{len(results)}")
        print(f"{'='*50}")

        return results


# ============ 测试代码 ============
if __name__ == "__main__":
    import numpy as np

    print("=" * 50)
    print("多智能体辩论系统测试")
    print("=" * 50)
    print("注意：请先设置 DEEPSEEK_API_KEY 环境变量")
    print()

    parent = Factor(
        id=1,
        expression="rank(ts_mean(volume, 20))",
        description="20日均量排名，捕捉成交量异动",
        semantic_vector=np.random.randn(768),
        quality_score=0.7,
        parent_id=None
    )

    existing_factors = []

    debate = MultiAgentDebate()
    results = debate.run_debate(parent, existing_factors)

    print("\n" + "=" * 50)
    print("辩论结果汇总")
    print("=" * 50)
    for i, r in enumerate(results):
        print(f"\n候选 {i+1}:")
        print(f"  表达式: {r.candidate.expression}")
        print(f"  逻辑: {r.candidate.logic[:50]}...")
        print(f"  是否通过: {'✅ 通过' if r.passed else '❌ 未通过'}")
        print(f"  最终判定: {r.final_verdict}")