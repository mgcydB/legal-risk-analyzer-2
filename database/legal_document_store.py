"""
法律文档存储和检索模块

负责多格式文档解析、文本分块、文档入库和语义搜索。
参考 easy-data-x-ai 的简洁模式，使用混合检索提升检索质量。
"""

# 导入操作系统接口模块
import os
# 导入正则表达式模块
import re
# 导入 dataclass 用于定义数据结构
from dataclasses import dataclass
# 导入 datetime 用于记录时间戳
from datetime import datetime
# 导入 Path 用于处理文件路径
from pathlib import Path
# 导入类型提示工具
from typing import Any, Dict, List, Optional

# 导入 PDF 解析库
from pypdf import PdfReader
# 导入 Word 文档解析库
from docx import Document

# 从当前包的 seekdb_client 模块导入 SeekDB 工具函数
from database.seekdb_client import (
    get_or_create_collection,
    get_seekdb_client,
    hybrid_search,
)
# 导入项目配置类
from config import Config


# 使用 dataclass 定义法律文档数据结构
@dataclass
class LegalDocument:
    """法律文档数据结构：描述知识库中的单个文档块"""
    id: str                  # 文档块唯一标识
    title: str               # 文档标题
    content: str             # 文档内容
    doc_type: str            # 文档类型（合同、法律、法规等）
    source_file: str         # 来源文件名
    chunk_index: int         # 分块索引
    metadata: Dict[str, Any] # 额外元数据
    created_at: str          # 创建时间


class LegalDocumentStore:
    """
    法律文档存储和检索

    使用 SeekDB 存储法律文档，支持：
    - 多格式解析 (PDF / Word / TXT)
    - 中文优化的文本分块
    - 混合检索（向量 + 关键词 + RRF 融合排序）
    - 增量写入（无需全量重建）
    """

    def __init__(self):
        # 初始化 SeekDB 客户端
        self.client = get_seekdb_client()
        # 获取或创建法律文档集合
        self.legal_collection = get_or_create_collection(
            self.client, Config.LEGAL_COLLECTION_NAME
        )
        # 获取或创建风险知识集合
        self.risk_collection = get_or_create_collection(
            self.client, Config.RISK_COLLECTION_NAME
        )

    # ============================================================
    # 文档解析
    # ============================================================

    def parse_pdf(self, file_path: str) -> List[str]:
        """解析 PDF 文件，返回每页文本列表"""
        reader = PdfReader(file_path)
        texts = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                texts.append(text.strip())
        return texts

    def parse_docx(self, file_path: str) -> List[str]:
        """解析 Word 文件，返回每个段落的文本列表"""
        doc = Document(file_path)
        texts = []
        for para in doc.paragraphs:
            if para.text and para.text.strip():
                texts.append(para.text.strip())
        return texts

    def parse_txt(self, file_path: str) -> List[str]:
        """解析文本文件，返回文件内容列表"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        return [content] if content else []

    def parse_document(self, file_path: str) -> List[str]:
        """根据文件类型自动选择对应的解析器"""
        path = Path(file_path)
        suffix = path.suffix.lower()

        # 定义文件后缀到解析器方法的映射
        parsers = {
            ".pdf": self.parse_pdf,
            ".docx": self.parse_docx,
            ".doc": self.parse_docx,
            ".txt": self.parse_txt,
        }

        parser = parsers.get(suffix)
        if not parser:
            raise ValueError(f"不支持的文件类型: {suffix}，支持: {', '.join(parsers.keys())}")

        return parser(file_path)

    # ============================================================
    # 文本分块（中文优化）
    # ============================================================

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        中文优化文本分块

        按中文标点（句号、感叹号、问号、换行）分割文本，
        控制每个 chunk 在 chunk_size 左右，并保留 overlap 重叠。

        Args:
            text: 原始文本
            chunk_size: 目标块大小（字符数）
            overlap: 重叠大小

        Returns:
            文本块列表
        """
        sentences = re.split(r"[。！？\n]", text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if not sentence or not sentence.strip():
                continue

            if len(current_chunk) + len(sentence) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # 保留 overlap：取上一个 chunk 的尾部
                if chunks and overlap > 0:
                    current_chunk = chunks[-1][-overlap:] + sentence
                else:
                    current_chunk = sentence
            else:
                current_chunk += sentence + "。"

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    # ============================================================
    # 文档入库（支持增量写入）
    # ============================================================

    def add_document(
        self,
        file_path: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        添加法律文档到知识库（增量写入）

        参考 easy-data-x-ai (d3_4_production.py) 的增量更新模式：
        支持对已有集合追加数据，不需要每次都删库重建。

        Args:
            file_path: 文件路径
            doc_type: 文档类型
            title: 文档标题
            metadata: 额外元数据

        Returns:
            添加的文档块数量
        """
        path = Path(file_path)
        doc_title = title or path.stem

        # 解析文档并分块
        texts = self.parse_document(file_path)
        all_chunks = []
        for text in texts:
            all_chunks.extend(self.chunk_text(text))

        if not all_chunks:
            return 0

        # 增量写入：先检查是否已存在，避免重复
        ids = []
        documents = []
        metadatas = []
        for i, chunk in enumerate(all_chunks):
            chunk_id = f"{path.stem}_{i}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "source_file": path.name,
                "chunk_index": i,
                "doc_type": doc_type,
                "title": doc_title,
                "created_at": datetime.now().isoformat(),
                **(metadata or {}),
            })

        # 增量写入（不删除已有数据）
        existing = self.legal_collection.get(ids=ids)
        existing_ids = set(existing.get("ids", [])) if existing and existing.get("ids") else set()
        new_ids, new_docs, new_metas = [], [], []
        for chunk_id, doc, meta in zip(ids, documents, metadatas):
            if chunk_id not in existing_ids:
                new_ids.append(chunk_id)
                new_docs.append(doc)
                new_metas.append(meta)

        if new_ids:
            self.legal_collection.add(ids=new_ids, documents=new_docs, metadatas=new_metas)

        return len(new_ids)

    def add_text(
        self,
        text: str,
        doc_id: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        直接添加文本内容（增量写入）

        Args:
            text: 文本内容
            doc_id: 文档 ID
            doc_type: 文档类型
            title: 文档标题
            metadata: 额外元数据

        Returns:
            添加的文档块数量
        """
        chunks = self.chunk_text(text)
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_{i}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "source_file": doc_id,
                "chunk_index": i,
                "doc_type": doc_type,
                "title": title or doc_id,
                "created_at": datetime.now().isoformat(),
                **(metadata or {}),
            })

        # 增量写入
        existing = self.legal_collection.get(ids=ids)
        existing_ids = set(existing.get("ids", [])) if existing and existing.get("ids") else set()
        new_ids, new_docs, new_metas = [], [], []
        for chunk_id, doc, meta in zip(ids, documents, metadatas):
            if chunk_id not in existing_ids:
                new_ids.append(chunk_id)
                new_docs.append(doc)
                new_metas.append(meta)

        if new_ids:
            self.legal_collection.add(ids=new_ids, documents=new_docs, metadatas=new_metas)

        return len(new_ids)

    # ============================================================
    # 搜索（混合检索）
    # ============================================================

    def search(
        self,
        query: str,
        n_results: int = 5,
        doc_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        混合检索法律文档

        使用向量语义 + 关键词混合检索 + RRF 融合排序，
        在保证语义匹配的同时兼顾关键词精确匹配。

        Args:
            query: 查询文本
            n_results: 返回结果数量（推荐 3~5）
            doc_type: 过滤文档类型

        Returns:
            搜索结果列表
        """
        # 构建过滤条件（如果指定了文档类型）
        where = {"doc_type": doc_type} if doc_type else None
        return hybrid_search(
            collection=self.legal_collection,
            query=query,
            top_k=n_results,
            where=where,
        )

    # ============================================================
    # 风险知识管理
    # ============================================================

    def add_risk_knowledge(
        self,
        risk_type: str,
        description: str,
        legal_basis: str,
        severity: str = "medium",
        suggestions: Optional[str] = None,
    ):
        """添加风险知识到知识库（用于丰富系统的风险识别能力）"""
        # 生成唯一的风险知识 ID
        risk_id = f"risk_{risk_type}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        # 构建风险知识内容文本
        content = f"风险类型: {risk_type}\n描述: {description}\n法律依据: {legal_basis}"
        if suggestions:
            content += f"\n建议措施: {suggestions}"

        # 将风险知识添加到风险集合中
        self.risk_collection.add(
            ids=[risk_id],
            documents=[content],
            metadatas=[{
                "risk_type": risk_type,
                "severity": severity,
                "legal_basis": legal_basis,
                "created_at": datetime.now().isoformat(),
            }],
        )

    def search_risk_knowledge(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """搜索风险知识（使用混合检索）"""
        return hybrid_search(
            collection=self.risk_collection,
            query=query,
            top_k=n_results,
        )

    # ============================================================
    # 统计
    # ============================================================

    def get_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息（返回文档块数、唯一文件数、风险知识数等）"""
        legal_count = self.legal_collection.count()
        risk_count = self.risk_collection.count()

        # 获取法律文档的元数据
        legal_results = self.legal_collection.get(limit=10000, include=["metadatas"])
        # 获取风险知识的元数据
        risk_results = self.risk_collection.get(limit=10000, include=["metadatas"])

        legal_metadatas = legal_results.get("metadatas", []) if isinstance(legal_results, dict) else []
        risk_metadatas = risk_results.get("metadatas", []) if isinstance(risk_results, dict) else []

        # 统计唯一的源文件数和风险类型数
        unique_legal_files = {m.get("source_file") for m in legal_metadatas if m and m.get("source_file")}
        risk_types = {m.get("risk_type") for m in risk_metadatas if m and m.get("risk_type")}

        return {
            "legal_documents": {
                "total_chunks": legal_count,
                "unique_files": len(unique_legal_files),
            },
            "risk_knowledge": {
                "total_items": risk_count,
                "risk_types": list(risk_types),
            },
        }
