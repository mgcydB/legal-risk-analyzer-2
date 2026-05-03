"""
SeekDB 向量数据库客户端模块

参考 easy-data-x-ai 项目 (code/D3/d3_2_agentic_rag.py)，
采用简洁的 pyseekdb Client 初始化方式，
支持混合检索（向量 + 关键词 + RRF 融合排序）。
"""

# 导入类型提示工具
from typing import List, Optional

# 导入 SeekDB 客户端和 EmbeddingFunction 基类
from pyseekdb import Client, EmbeddingFunction
# 导入 OpenAI 客户端用于调用 Embedding API
from openai import OpenAI

# 导入项目配置类
from config import Config


# 定义类型别名
Documents = List[str]
Embeddings = List[List[float]]


class OpenAIEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    使用 OpenAI 兼容 API 的 Embedding 函数

    默认使用硅基流动 BAAI/bge-m3 模型（1024 维），
    支持任何 OpenAI 兼容的 Embedding API。
    """

    def __init__(self):
        # 从配置中读取 Embedding 配置
        config = Config.get_embedding_config()
        self.model_name = config["model_name"]
        self.api_key = config["api_key"]
        self.base_url = config["base_url"]
        self._dimension = config["dims"]
        # 延迟初始化 OpenAI 客户端
        self._client = None

    def _ensure_client(self):
        """确保 OpenAI 客户端已初始化（懒加载模式）"""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @property
    def dimension(self) -> int:
        """返回 Embedding 向量维度"""
        return self._dimension

    def get_config(self) -> dict:
        """返回 Embedding 配置信息，用于 SeekDB 持久化"""
        return {
            "model_name": self.model_name,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "dimension": self._dimension,
        }

    def support_persistence(self) -> bool:
        """是否支持持久化配置"""
        return True

    def __call__(self, input: Documents) -> Embeddings:
        """调用 Embedding API 将文本转换为向量"""
        if isinstance(input, str):
            input = [input]
        if not input:
            return []

        self._ensure_client()
        response = self._client.embeddings.create(model=self.model_name, input=input)
        return [item.embedding for item in response.data]


# ============================================================
# 全局客户端缓存（嵌入式模式，每个缓存 key 对应一个独立数据库实例）
# ============================================================
_client_cache: dict = {}


def get_seekdb_client(path: Optional[str] = None) -> Client:
    """
    获取 SeekDB 嵌入式客户端

    参考 easy-data-x-ai 示例，使用 Client(path=...) 指定数据库存储路径。
    如果 path 为 None，使用配置中的默认路径。

    Args:
        path: 数据库文件路径（可选）

    Returns:
        SeekDB Client 实例
    """
    db_path = path or Config.SEEKDB_DIR

    # 使用缓存避免重复创建客户端实例
    if db_path not in _client_cache:
        _client_cache[db_path] = Client(path=db_path)

    return _client_cache[db_path]


def get_embedding_function() -> OpenAIEmbeddingFunction:
    """获取 Embedding 函数实例"""
    return OpenAIEmbeddingFunction()


def get_or_create_collection(
    client: Client,
    collection_name: str,
    drop_if_exists: bool = False,
) -> object:
    """
    获取或创建 Collection

    参考 easy-data-x-ai 示例，不传入 embedding_function，
    让 SeekDB 使用内置的默认 embedding 处理。

    Args:
        client: SeekDB 客户端
        collection_name: Collection 名称
        drop_if_exists: 是否删除已存在的 Collection

    Returns:
        Collection 对象
    """
    if drop_if_exists and client.has_collection(collection_name):
        client.delete_collection(collection_name)

    if client.has_collection(collection_name) and not drop_if_exists:
        return client.get_collection(collection_name)

    return client.create_collection(name=collection_name)


def hybrid_search(
    collection: object,
    query: str,
    top_k: int = 5,
    where: Optional[dict] = None,
) -> List[dict]:
    """
    混合检索：向量语义搜索 + 全文关键词搜索 + RRF 融合排序

    参考 easy-data-x-ai (code/D3/d3_2_agentic_rag.py) 的混合检索模式：
    使用 RRF (Reciprocal Rank Fusion) 算法融合两种检索结果，
    在保证语义匹配的同时兼顾关键词精确匹配。

    Args:
        collection: SeekDB Collection
        query: 查询文本
        top_k: 返回结果数量
        where: 元数据过滤条件

    Returns:
        检索结果列表 [{"id": ..., "content": ..., "metadata": ..., "distance": ...}]
    """
    # 提取查询中的关键词（用于全文搜索）
    keywords = [w for w in query.split() if len(w) > 1]
    keyword = keywords[0] if keywords else query

    try:
        # 使用 SeekDB 的 hybrid_search 进行混合检索
        results = collection.hybrid_search(
            query={"where_document": {"$contains": keyword}, "n_results": top_k + 2},
            knn={"query_texts": [query], "n_results": top_k + 2},
            rank={"rrf": {}},
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        # 如果混合检索不可用（如旧版 pyseekdb），降级为纯向量检索
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    # 将检索结果转换为统一的字典列表格式
    search_results = []
    if results and results.get("ids"):
        for i, doc_id in enumerate(results["ids"][0]):
            search_results.append({
                "id": doc_id,
                "content": results["documents"][0][i] if results.get("documents") else "",
                "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": results["distances"][0][i] if results.get("distances") else 0,
            })

    return search_results
