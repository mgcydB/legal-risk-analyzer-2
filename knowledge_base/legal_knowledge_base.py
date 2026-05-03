"""
法律知识库模块

负责文档解析、智能分块、模式检测和知识库管理。
参考 easy-data-x-ai 的 Agentic RAG 设计，为 Agent 提供高质量的知识检索。

核心能力：
- 多格式文档解析 (PDF / Word / TXT)
- 中文优化的文本分块
- 18 个法律风险正则模式（6 大类）
- 混合检索（向量 + 关键词 + RRF 融合排序）
"""

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pypdf import PdfReader
from docx import Document as DocxDocument

from config import Config
from database import LegalDocumentStore


@dataclass
class ParsedDocument:
    """解析后的文档结构"""
    content: str
    metadata: Dict[str, Any]
    chunks: List[str]


@dataclass
class RiskAnalysisResult:
    """风险分析结果"""
    risk_type: str
    description: str
    severity: str
    legal_basis: str
    location: str
    suggestions: str


class LegalKnowledgeBase:
    """
    法律知识库管理模块

    基于 SeekDB 实现知识存储和检索，提供：
    - 多格式文档解析和智能分块
    - 法律风险模式检测（6 大类 18 个正则）
    - 混合检索（向量 + 关键词 + RRF 融合）
    """

    def __init__(self):
        self.doc_store = LegalDocumentStore()

        # 中文优化的分隔符（按优先级排序）
        self._separators = ["\n\n", "\n", "。", "！", "？", "；", ".", " ", ""]

        # 6 大类 18 个法律风险正则模式
        self.legal_risk_patterns = {
            "合同主体风险": [
                r"甲方.*?未明确",
                r"乙方.*?资质不全",
                r"签约主体.*?不一致",
            ],
            "条款缺失风险": [
                r"未约定.*?违约责任",
                r"缺少.*?争议解决条款",
                r"未明确.*?付款条件",
            ],
            "法律合规风险": [
                r"违反.*?法律规定",
                r"不符合.*?法规要求",
                r"超越.*?经营范围",
            ],
            "权利义务不对等": [
                r"单方面.*?解除合同",
                r"仅.*?承担.*?责任",
                r"不承担.*?任何责任",
            ],
            "保密条款风险": [
                r"保密期限.*?不明确",
                r"保密范围.*?过宽",
                r"未约定.*?保密义务",
            ],
            "知识产权风险": [
                r"知识产权.*?归属不明",
                r"侵权.*?责任.*?未约定",
                r"许可使用.*?范围不清",
            ],
        }

    # ============================================================
    # 文档解析
    # ============================================================

    def parse_pdf(self, file_path: str) -> ParsedDocument:
        """解析 PDF 文件"""
        reader = PdfReader(file_path)
        text_content = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                text_content.append(f"[第{page_num + 1}页]\n{text.strip()}")

        content = "\n\n".join(text_content)
        chunks = self._chunk_text(content)

        return ParsedDocument(
            content=content,
            metadata={
                "source_file": Path(file_path).name,
                "file_type": "pdf",
                "page_count": len(reader.pages),
                "created_at": datetime.now().isoformat(),
            },
            chunks=chunks,
        )

    def parse_docx(self, file_path: str) -> ParsedDocument:
        """解析 Word 文件"""
        doc = DocxDocument(file_path)
        paragraphs = []
        for para in doc.paragraphs:
            if para.text and para.text.strip():
                paragraphs.append(para.text.strip())

        content = "\n\n".join(paragraphs)
        chunks = self._chunk_text(content)

        return ParsedDocument(
            content=content,
            metadata={
                "source_file": Path(file_path).name,
                "file_type": "docx",
                "paragraph_count": len(paragraphs),
                "created_at": datetime.now().isoformat(),
            },
            chunks=chunks,
        )

    def parse_txt(self, file_path: str) -> ParsedDocument:
        """解析文本文件"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        chunks = self._chunk_text(content)

        return ParsedDocument(
            content=content,
            metadata={
                "source_file": Path(file_path).name,
                "file_type": "txt",
                "created_at": datetime.now().isoformat(),
            },
            chunks=chunks,
        )

    def parse_document(self, file_path: str) -> ParsedDocument:
        """根据文件类型自动选择解析器"""
        path = Path(file_path)
        suffix = path.suffix.lower()

        parsers = {
            ".pdf": self.parse_pdf,
            ".docx": self.parse_docx,
            ".doc": self.parse_docx,
            ".txt": self.parse_txt,
        }

        parser = parsers.get(suffix)
        if not parser:
            raise ValueError(f"不支持的文件类型: {suffix}")

        return parser(file_path)

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        中文优化文本分块

        按中文标点符号分割，控制每个 chunk 在 chunk_size 左右。
        与 LangChain RecursiveCharacterTextSplitter 效果相当，
        但不依赖 LangChain。
        """
        # 按分隔符切分
        segments = re.split(r"[。！？\n]", text)
        chunks = []
        current_chunk = ""

        for segment in segments:
            if not segment or not segment.strip():
                continue

            if len(current_chunk) + len(segment) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                if chunks and overlap > 0:
                    current_chunk = chunks[-1][-overlap:] + segment
                else:
                    current_chunk = segment
            else:
                current_chunk += segment + "。"

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    # ============================================================
    # 知识库管理
    # ============================================================

    def add_document(
        self,
        file_path: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """添加文档到知识库"""
        parsed = self.parse_document(file_path)
        combined_metadata = {
            **parsed.metadata,
            "doc_type": doc_type,
            "title": title or Path(file_path).stem,
            **(metadata or {}),
        }
        return self.doc_store.add_text(
            text=parsed.content,
            doc_id=Path(file_path).stem,
            doc_type=doc_type,
            title=title,
            metadata=combined_metadata,
        )

    def add_text_content(
        self,
        content: str,
        doc_id: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """直接添加文本到知识库"""
        combined_metadata = {
            "doc_type": doc_type,
            "title": title or doc_id,
            "created_at": datetime.now().isoformat(),
            **(metadata or {}),
        }
        return self.doc_store.add_text(
            text=content,
            doc_id=doc_id,
            doc_type=doc_type,
            title=title,
            metadata=combined_metadata,
        )

    def search(self, query: str, n_results: int = 5, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        搜索知识库（混合检索）

        使用向量 + 关键词混合检索 + RRF 融合排序。
        """
        return self.doc_store.search(query, n_results, doc_type)

    # ============================================================
    # 风险模式检测
    # ============================================================

    def detect_risks_by_patterns(self, content: str) -> List[Dict[str, Any]]:
        """
        基于正则模式检测法律风险

        使用 6 大类 18 个正则模式快速识别已知风险，
        作为 LLM 分析的补充，提供快速预检能力。

        Args:
            content: 文档内容

        Returns:
            检测到的风险点列表
        """
        detected_risks = []

        for risk_type, patterns in self.legal_risk_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, content)
                for match in matches:
                    start = max(0, match.start() - 50)
                    end = min(len(content), match.end() + 50)
                    context = content[start:end]

                    detected_risks.append({
                        "risk_type": risk_type,
                        "matched_text": match.group(),
                        "context": context,
                        "position": match.start(),
                    })

        return detected_risks

    def get_relevant_laws(self, risk_type: str) -> List[Dict[str, Any]]:
        """获取与风险类型相关的法律知识"""
        return self.doc_store.search_risk_knowledge(risk_type, n_results=3)

    def add_risk_knowledge(
        self,
        risk_type: str,
        description: str,
        legal_basis: str,
        severity: str = "medium",
        suggestions: Optional[str] = None,
    ):
        """添加风险知识到知识库"""
        self.doc_store.add_risk_knowledge(
            risk_type=risk_type,
            description=description,
            legal_basis=legal_basis,
            severity=severity,
            suggestions=suggestions,
        )

    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        return self.doc_store.get_stats()
