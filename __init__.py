"""
法律文件风险点分析系统 v0.2.0

基于 SeekDB 的 Agentic RAG + 智能记忆系统

架构特点：
- Agentic RAG：Agent 自主决定是否检索知识库（按需检索，更高效）
- 混合检索：向量语义 + 关键词搜索 + RRF 融合排序
- 持久化记忆：基于 SeekDB 的语义记忆，跨会话保留
- 遗忘曲线：30 天半衰期的时效性权重 + 访问次数加权
- 自动提炼：LLM 从对话中自动提取用户事实和偏好
- 增量写入：支持数据追加，无需全量重建知识库

快速开始：
1. 复制 .env.example 为 .env（如已有 .env 则跳过）
2. 配置 API Key（SILICONFLOW_API_KEY 或 DEEPSEEK_API_KEY）
3. 运行: python -m examples.demo
"""

# 定义当前包的版本号
__version__ = "0.2.0"

# 从 analyzer 模块导入核心分析类和枚举
from analyzer import LegalRiskAnalyzer, AnalysisResult, RiskPoint, RiskSeverity
# 从 agent 模块导入法律风险分析 Agent
from agent import LegalRiskAgent
# 从 knowledge_base 模块导入法律知识库
from knowledge_base import LegalKnowledgeBase
# 从 memory 模块导入记忆管理器
from memory import MemoryManager
# 从 database 模块导入法律文档存储
from database import LegalDocumentStore

# 定义包的公开接口，控制 from xxx import * 时的导入行为
__all__ = [
    "LegalRiskAgent",
    "LegalRiskAnalyzer",
    "AnalysisResult",
    "RiskPoint",
    "RiskSeverity",
    "LegalDocumentStore",
    "LegalKnowledgeBase",
    "MemoryManager",
]
