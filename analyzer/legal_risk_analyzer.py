"""
法律风险分析核心引擎

整合 LLM + 知识库 + 记忆系统进行法律文档风险评估。

核心流程（参考 easy-data-x-ai 的 Agentic RAG 思路）：
1. 获取用户上下文（记忆系统）
2. 模式检测（18 个正则模式快速识别已知风险）
3. 语义检索（混合检索相关法律知识和风险知识）
4. LLM 深度分析（基于检索到的上下文）
5. 合并检测结果，保存分析记忆
"""

# 导入 JSON 模块用于解析 LLM 返回的结果
import json
# 导入 dataclass 和 field 用于定义数据结构
from dataclasses import dataclass, field
# 导入 datetime 用于记录分析时间
from datetime import datetime
# 导入 Enum 用于定义枚举类型
from enum import Enum
# 导入类型提示工具
from typing import Any, Dict, List, Optional

# 导入 OpenAI 客户端用于调用 LLM API
from openai import OpenAI

# 导入项目配置类
from config import Config
# 导入法律知识库
from knowledge_base import LegalKnowledgeBase
# 导入记忆管理器
from memory import MemoryManager


# 定义风险严重程度枚举类
class RiskSeverity(str, Enum):
    """风险严重程度枚举"""
    LOW = "low"         # 低风险
    MEDIUM = "medium"   # 中等风险
    HIGH = "high"       # 高风险
    CRITICAL = "critical"  # 严重风险


# 使用 dataclass 定义风险点数据结构
@dataclass
class RiskPoint:
    """风险点数据结构：描述单个风险点的详细信息"""
    risk_type: str          # 风险类型（如合同主体风险、条款缺失风险等）
    description: str        # 风险的具体描述
    severity: RiskSeverity  # 风险严重程度
    location: str           # 风险所在位置（原文引用）
    legal_basis: str        # 相关法律依据
    suggestions: str        # 修改建议
    confidence: float = 0.8 # 置信度（默认 0.8）


# 使用 dataclass 定义分析结果数据结构
@dataclass
class AnalysisResult:
    """分析结果数据结构：包含文档分析后的完整结果"""
    document_title: str          # 文档标题
    doc_type: str                # 文档类型
    risk_points: List[RiskPoint] # 风险点列表
    summary: str                 # 风险摘要
    recommendations: List[str]   # 总体建议列表
    # 分析时间，默认值为当前时间的 ISO 格式字符串
    analyzed_at: str = field(default_factory=lambda: datetime.now().isoformat())


# 定义文档风险分析的 Prompt 模板
RISK_ANALYSIS_PROMPT = """你是一位专业的法律风险评估专家。请仔细分析以下法律文档，识别其中的风险点。

文档类型：{doc_type}
文档标题：{title}

文档内容：
{content}

{risk_context}

{user_context}

请按照以下 JSON 格式输出分析结果：
{{
    "risk_points": [
        {{
            "risk_type": "风险类型（如：合同主体风险、条款缺失风险、法律合规风险、权利义务不对等、保密条款风险、知识产权风险）",
            "description": "风险的具体描述",
            "severity": "low/medium/high/critical",
            "location": "风险所在位置（原文引用）",
            "legal_basis": "相关法律依据（如：《民法典》第xxx条）",
            "suggestions": "具体的修改建议"
        }}
    ],
    "summary": "整体风险评估摘要（包含总体风险等级判断）",
    "recommendations": ["建议1", "建议2"]
}}

分析要求：
1. 逐一审查文档中的每一条关键条款
2. 识别所有潜在的法律风险点，包括隐蔽风险
3. 评估每个风险的严重程度（critical=严重违反法律，high=高风险，medium=需要关注，low=轻微问题）
4. 提供具体的法律依据，引用相关法律条文
5. 给出切实可行的修改建议
6. 区分模式匹配发现的风险和 LLM 分析发现的风险"""

LEGAL_QA_PROMPT = """你是一位专业的法律顾问。请根据以下检索到的法律知识，准确回答用户的问题。

用户问题：{query}

从知识库检索到的相关法律知识：
{legal_knowledge}

{user_context}

回答要求：
1. 基于检索到的法律知识提供专业、准确的回答
2. 引用具体的法律条文时，注明出处和条款编号
3. 如果知识库中没有足够的信息，请诚实告知用户
4. 使用通俗易懂的语言解释法律概念"""


class LegalRiskAnalyzer:
    """
    法律风险点分析核心模块

    整合 SeekDB（混合检索）和记忆系统（个性化上下文），
    实现"模式匹配 + 语义检索 + LLM 分析"三重风险检测。
    """

    def __init__(self):
        # 从配置中读取 LLM 配置并初始化 OpenAI 客户端
        llm_config = Config.get_llm_config()
        self.client = OpenAI(
            api_key=llm_config["api_key"],
            base_url=llm_config["base_url"],
        )
        # 记录当前使用的模型名称
        self.model = llm_config["model_name"]

        # 初始化知识库和记忆管理器
        self.knowledge_base = LegalKnowledgeBase()
        self.memory_manager = MemoryManager()

    def analyze_document(
        self,
        content: str,
        doc_type: str = "contract",
        title: str = "未命名文档",
        user_id: Optional[str] = None,
    ) -> AnalysisResult:
        """
        分析法律文档，识别风险点

        流程：
        1. 获取用户上下文 -> 个性化分析
        2. 模式检测 -> 快速识别 18 种已知风险模式
        3. 语义检索 -> 检索相关法律知识和风险知识
        4. LLM 分析 -> 深度语义分析
        5. 合并结果 -> 保存分析记忆

        Args:
            content: 文档内容
            doc_type: 文档类型
            title: 文档标题
            user_id: 用户 ID（用于记忆管理）

        Returns:
            分析结果
        """
        # 步骤 1：获取用户上下文（如果有用户 ID，从记忆系统检索相关上下文）
        user_context = ""
        if user_id:
            user_context = self.memory_manager.get_context_for_analysis(user_id, f"分析{doc_type}风险")

        # 步骤 2：模式检测（快速识别已知风险模式）
        pattern_risks = self.knowledge_base.detect_risks_by_patterns(content)

        # 步骤 3：语义检索相关法律知识和风险知识
        risk_context_parts = []

        # 检索法律知识（使用混合检索获取相关法规）
        relevant_laws = self.knowledge_base.search(f"{doc_type} 法律风险 合规", n_results=3)
        if relevant_laws:
            law_texts = [f"【{r['metadata'].get('title', '相关法律')}】{r['content']}" for r in relevant_laws]
            risk_context_parts.append("相关法律知识：\n" + "\n".join(law_texts))

        # 检索风险知识（获取与当前文档类型相关的风险知识）
        relevant_risks = self.knowledge_base.get_relevant_laws(f"{doc_type} 风险")
        if relevant_risks:
            risk_texts = [f"【{r['metadata'].get('risk_type', '风险知识')}】{r['content']}" for r in relevant_risks]
            risk_context_parts.append("已知风险模式：\n" + "\n".join(risk_texts))

        risk_context = "\n\n".join(risk_context_parts) if risk_context_parts else ""

        # 步骤 4：构建 Prompt 并调用 LLM 进行深度分析
        prompt = RISK_ANALYSIS_PROMPT.format(
            doc_type=doc_type,
            title=title,
            content=content[:4000],
            risk_context=f"\n参考信息：\n{risk_context}" if risk_context else "",
            user_context=f"\n用户上下文：{user_context}" if user_context else "",
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一位专业的法律风险评估专家，请用中文回答。"},
                {"role": "user", "content": prompt},
            ],
            temperature=Config.LLM_TEMPERATURE,
        )

        # 步骤 5：解析 LLM 返回的 JSON 结果
        try:
            result_text = response.choices[0].message.content
            # 尝试从 Markdown 代码块中提取 JSON
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]
            result_json = json.loads(result_text.strip())
        except (json.JSONDecodeError, IndexError):
            # JSON 解析失败时，使用原始内容作为摘要
            result_json = {
                "risk_points": [],
                "summary": response.choices[0].message.content,
                "recommendations": [],
            }

        # 合并 LLM 分析结果（将 JSON 转换为 RiskPoint 对象列表）
        risk_points = []
        for rp in result_json.get("risk_points", []):
            severity_str = rp.get("severity", "medium").lower()
            # 映射严重程度字符串到枚举值
            severity = RiskSeverity(severity_str) if severity_str in ["low", "medium", "high", "critical"] else RiskSeverity.MEDIUM

            risk_points.append(RiskPoint(
                risk_type=rp.get("risk_type", "未知风险"),
                description=rp.get("description", ""),
                severity=severity,
                location=rp.get("location", ""),
                legal_basis=rp.get("legal_basis", ""),
                suggestions=rp.get("suggestions", ""),
            ))

        # 合并模式检测结果（将正则匹配结果也加入风险点列表）
        for pr in pattern_risks:
            risk_points.append(RiskPoint(
                risk_type=pr["risk_type"],
                description=f"模式匹配检测：{pr['matched_text']}",
                severity=RiskSeverity.MEDIUM,
                location=pr["context"],
                legal_basis="待确认",
                suggestions="建议进一步审查相关条款",
                confidence=0.7,
            ))

        # 按严重程度排序（严重 -> 高 -> 中 -> 低）
        severity_order = {RiskSeverity.CRITICAL: 0, RiskSeverity.HIGH: 1, RiskSeverity.MEDIUM: 2, RiskSeverity.LOW: 3}
        risk_points.sort(key=lambda x: severity_order.get(x.severity, 2))

        # 构建最终的分析结果对象
        analysis_result = AnalysisResult(
            document_title=title,
            doc_type=doc_type,
            risk_points=risk_points,
            summary=result_json.get("summary", ""),
            recommendations=result_json.get("recommendations", []),
        )

        # 保存分析记忆到记忆系统（用于后续个性化分析）
        if user_id:
            self.memory_manager.add_analysis_memory(
                user_id=user_id,
                document_title=title,
                risk_summary=f"共 {len(risk_points)} 个风险点",
                doc_type=doc_type,
            )

        return analysis_result

    def analyze_file(
        self,
        file_path: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> AnalysisResult:
        """分析法律文件（从文件路径读取并解析文档内容后进行分析）"""
        # 使用知识库解析文档
        parsed = self.knowledge_base.parse_document(file_path)
        # 使用传入的标题或从元数据中获取文件名作为标题
        doc_title = title or parsed.metadata.get("source_file", "未命名文档")
        return self.analyze_document(
            content=parsed.content,
            doc_type=doc_type,
            title=doc_title,
            user_id=user_id,
        )

    def answer_question(
        self,
        query: str,
        user_id: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> str:
        """
        回答法律问题

        基于知识库混合检索结果生成回答。

        Args:
            query: 用户问题
            user_id: 用户 ID
            doc_type: 文档类型过滤

        Returns:
            回答内容
        """
        # 混合检索相关知识（使用向量 + 关键词混合检索）
        legal_knowledge_results = self.knowledge_base.search(
            query, n_results=5, doc_type=doc_type
        )
        # 将检索结果拼接为知识文本
        legal_knowledge = "\n\n".join([
            f"【{r['metadata'].get('title', '相关法律知识')}】\n{r['content']}"
            for r in legal_knowledge_results
        ])

        # 获取用户上下文（用于个性化回答）
        user_context = ""
        if user_id:
            user_context = self.memory_manager.get_context_for_analysis(user_id, query)
            # 将查询记录保存到记忆系统
            self.memory_manager.add_query_memory(user_id, query, doc_type)

        # 构建问答 Prompt
        prompt = LEGAL_QA_PROMPT.format(
            query=query,
            legal_knowledge=legal_knowledge[:3000] if legal_knowledge else "未检索到相关法律知识。",
            user_context=f"\n用户上下文：{user_context}" if user_context else "",
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一位专业的法律顾问，请用中文回答。"},
                {"role": "user", "content": prompt},
            ],
            temperature=Config.LLM_TEMPERATURE,
        )

        return response.choices[0].message.content

    def add_document_to_knowledge_base(
        self,
        file_path: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
    ) -> int:
        """添加文件到知识库（从文件路径读取并解析后入库）"""
        return self.knowledge_base.add_document(
            file_path=file_path,
            doc_type=doc_type,
            title=title,
        )

    def add_text_to_knowledge_base(
        self,
        content: str,
        doc_id: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
    ) -> int:
        """添加文本内容到知识库（直接传入文本内容，无需文件）"""
        return self.knowledge_base.add_text_content(
            content=content,
            doc_id=doc_id,
            doc_type=doc_type,
            title=title,
        )

    def add_risk_knowledge(
        self,
        risk_type: str,
        description: str,
        legal_basis: str,
        severity: str = "medium",
        suggestions: Optional[str] = None,
    ):
        """添加风险知识到知识库（用于丰富系统的风险识别能力）"""
        self.knowledge_base.add_risk_knowledge(
            risk_type=risk_type,
            description=description,
            legal_basis=legal_basis,
            severity=severity,
            suggestions=suggestions,
        )

    def get_user_profile(self, user_id: str):
        """获取用户画像（从记忆系统中聚合用户的偏好和历史）"""
        return self.memory_manager.get_user_profile(user_id)

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息（返回知识库中文档和风险知识的数量）"""
        return self.knowledge_base.get_stats()
