# 从当前包的 seekdb_client 模块导入 SeekDB 相关工具函数
from .seekdb_client import (
    get_seekdb_client,
    get_embedding_function,
    get_or_create_collection,
    hybrid_search,
)
# 从当前包的 legal_document_store 模块导入文档存储类和数据结构
from .legal_document_store import LegalDocumentStore, LegalDocument

# 定义模块的公开接口
__all__ = [
    "get_seekdb_client",
    "get_embedding_function",
    "get_or_create_collection",
    "hybrid_search",
    "LegalDocumentStore",
    "LegalDocument",
]
