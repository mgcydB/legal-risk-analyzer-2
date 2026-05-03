# 导入类型提示工具
from typing import Any, Dict, List, Optional

# 导入 FastAPI 相关组件
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
# 导入 CORS 中间件用于处理跨域请求
from fastapi.middleware.cors import CORSMiddleware
# 导入 JSONResponse 用于返回 JSON 响应
from fastapi.responses import JSONResponse
# 导入 Pydantic 的 BaseModel 用于定义请求/响应数据模型
from pydantic import BaseModel

# 导入法律风险 Agent
from agent import LegalRiskAgent
# 导入分析结果类型
from analyzer import AnalysisResult


# 定义分析请求的数据模型
class AnalyzeRequest(BaseModel):
    """分析请求数据模型"""
    content: str                # 文档内容
    doc_type: str = "contract"  # 文档类型，默认为合同
    title: str = "未命名文档"    # 文档标题
    user_id: Optional[str] = None  # 用户 ID（可选）


# 定义分析响应的数据模型
class AnalyzeResponse(BaseModel):
    """分析响应数据模型"""
    document_title: str          # 文档标题
    doc_type: str                # 文档类型
    risk_points: List[Dict[str, Any]]  # 风险点列表
    summary: str                 # 风险摘要
    recommendations: List[str]   # 总体建议
    analyzed_at: str             # 分析时间


# 定义问题请求的数据模型
class QuestionRequest(BaseModel):
    """问题请求数据模型"""
    query: str                   # 用户问题
    user_id: Optional[str] = None  # 用户 ID（可选）
    doc_type: Optional[str] = None  # 文档类型过滤（可选）


# 定义添加文档请求的数据模型
class AddDocumentRequest(BaseModel):
    """添加文档请求数据模型"""
    content: str                 # 文档内容
    doc_id: str                  # 文档唯一标识
    doc_type: str = "contract"   # 文档类型，默认为合同
    title: Optional[str] = None  # 文档标题（可选）


# 定义聊天请求的数据模型
class ChatRequest(BaseModel):
    """聊天请求数据模型"""
    message: str                 # 用户消息
    user_id: Optional[str] = None  # 用户 ID（可选）


# 定义统计响应的数据模型
class StatsResponse(BaseModel):
    """统计响应数据模型"""
    legal_documents: Dict[str, Any]  # 法律文档统计
    risk_knowledge: Dict[str, Any]   # 风险知识统计


# 创建 FastAPI 应用实例
app = FastAPI(
    title="法律文件风险点分析系统 API",
    description="基于 SeekDB 的 Agentic RAG + 智能记忆系统 v0.2.0",
    version="0.2.0",
)

# 添加 CORS 中间件，允许所有来源访问（开发环境配置）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Agent 实例缓存字典（按用户 ID 缓存，避免重复创建）
_agent_cache: Dict[str, LegalRiskAgent] = {}


def get_agent(user_id: Optional[str] = None) -> LegalRiskAgent:
    """获取或创建 Agent 实例（使用缓存避免重复初始化）"""
    cache_key = user_id or "default"
    if cache_key not in _agent_cache:
        _agent_cache[cache_key] = LegalRiskAgent(user_id=user_id)
    return _agent_cache[cache_key]


# 定义根路径路由，返回 API 基本信息
@app.get("/")
async def root():
    """根路径：返回 API 基本信息和可用端点列表"""
    return {
        "message": "法律文件风险点分析系统 API",
        "version": "0.2.0",
        "endpoints": {
            "analyze": "/api/analyze",
            "question": "/api/question",
            "chat": "/api/chat",
            "add_document": "/api/document",
            "upload": "/api/upload",
            "stats": "/api/stats",
        },
    }


# 定义文档分析路由
@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_document(request: AnalyzeRequest):
    """
    分析法律文档

    识别文档中的风险点，提供风险评估和修改建议。
    """
    try:
        # 获取或创建对应用户的 Agent 实例
        agent = get_agent(request.user_id)
        # 调用 Agent 的文档分析功能
        result = agent.analyze_document(
            content=request.content,
            doc_type=request.doc_type,
            title=request.title,
        )

        # 将分析结果转换为响应模型并返回
        return AnalyzeResponse(
            document_title=result.document_title,
            doc_type=result.doc_type,
            risk_points=[
                {
                    "risk_type": rp.risk_type,
                    "description": rp.description,
                    "severity": rp.severity.value,
                    "location": rp.location,
                    "legal_basis": rp.legal_basis,
                    "suggestions": rp.suggestions,
                    "confidence": rp.confidence,
                }
                for rp in result.risk_points
            ],
            summary=result.summary,
            recommendations=result.recommendations,
            analyzed_at=result.analyzed_at,
        )
    except Exception as e:
        # 发生异常时返回 500 错误
        raise HTTPException(status_code=500, detail=str(e))


# 定义法律问题回答路由
@app.post("/api/question")
async def answer_question(request: QuestionRequest):
    """
    回答法律问题

    基于知识库检索相关法律知识，生成专业回答。
    """
    try:
        agent = get_agent(request.user_id)
        answer = agent.answer_question(
            query=request.query,
            doc_type=request.doc_type,
        )
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 定义 Agent 对话路由
@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    与 Agent 对话

    支持自然语言交互，自动选择合适的工具完成任务。
    """
    try:
        agent = get_agent(request.user_id)
        response = agent.chat(request.message)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 定义添加文档到知识库的路由
@app.post("/api/document")
async def add_document(request: AddDocumentRequest):
    """
    添加文档到知识库

    将法律文档存入知识库，支持后续检索和分析。
    """
    try:
        agent = get_agent()
        count = agent.add_document(
            content=request.content,
            doc_id=request.doc_id,
            doc_type=request.doc_type,
            title=request.title,
        )
        return {"success": True, "chunks_added": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 定义文档上传并分析的路由
@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = Form("contract"),
    title: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
):
    """
    上传文档并分析

    支持 PDF、Word、TXT 等格式的文档上传和分析。
    """
    try:
        # 读取上传的文件内容
        content = await file.read()

        # 根据文件后缀判断文件类型
        suffix = file.filename.split(".")[-1].lower() if file.filename else "txt"

        # 根据文件类型选择对应的解析方式
        if suffix == "pdf":
            # 解析 PDF 文件
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content))
            text_content = "\n".join([page.extract_text() for page in reader.pages])
        elif suffix in ["docx", "doc"]:
            # 解析 Word 文件
            from docx import Document
            import io
            doc = Document(io.BytesIO(content))
            text_content = "\n".join([para.text for para in doc.paragraphs])
        else:
            # 默认按 UTF-8 文本解析
            text_content = content.decode("utf-8")

        # 使用 Agent 分析文档内容
        agent = get_agent(user_id)
        result = agent.analyze_document(
            content=text_content,
            doc_type=doc_type,
            title=title or file.filename,
        )

        # 返回分析结果
        return AnalyzeResponse(
            document_title=result.document_title,
            doc_type=result.doc_type,
            risk_points=[
                {
                    "risk_type": rp.risk_type,
                    "description": rp.description,
                    "severity": rp.severity.value,
                    "location": rp.location,
                    "legal_basis": rp.legal_basis,
                    "suggestions": rp.suggestions,
                    "confidence": rp.confidence,
                }
                for rp in result.risk_points
            ],
            summary=result.summary,
            recommendations=result.recommendations,
            analyzed_at=result.analyzed_at,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 定义获取系统统计信息的路由
@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """
    获取系统统计信息

    返回知识库中的文档数量、风险知识等统计信息。
    """
    try:
        agent = get_agent()
        stats = agent.get_stats()
        return StatsResponse(
            legal_documents=stats.get("legal_documents", {}),
            risk_knowledge=stats.get("risk_knowledge", {}),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 定义获取用户画像的路由
@app.get("/api/profile/{user_id}")
async def get_user_profile(user_id: str):
    """
    获取用户画像

    返回用户的偏好设置、常分析的文档类型等信息。
    """
    try:
        from memory import MemoryManager
        # 创建记忆管理器实例
        memory_manager = MemoryManager()
        # 获取用户画像
        profile = memory_manager.get_user_profile(user_id)
        return {
            "user_id": profile.user_id,
            "preferences": profile.preferences,
            "frequently_analyzed_doc_types": profile.frequently_analyzed_doc_types,
            "common_risk_concerns": profile.common_risk_concerns,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 当直接运行此文件时，使用 uvicorn 启动服务
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
