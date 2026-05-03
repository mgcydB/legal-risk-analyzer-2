# 从当前包的 legal_knowledge_base 模块导入法律知识库核心类
from .legal_knowledge_base import LegalKnowledgeBase, ParsedDocument, RiskAnalysisResult

# 定义模块的公开接口
__all__ = [
    "LegalKnowledgeBase",
    "ParsedDocument",
    "RiskAnalysisResult",
]
