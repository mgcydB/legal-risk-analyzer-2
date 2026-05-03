"""
法律文件风险点分析系统 v0.2.0

基于 SeekDB 的 Agentic RAG + 智能记忆系统

架构升级（参考 easy-data-x-ai 项目）：
- 从 LangChain Tool Use 升级为原生 OpenAI Tool Use（更轻量、更可控）
- Agent 自主决策检索（Agentic RAG），而非每次都查知识库
- 混合检索：向量语义 + 关键词搜索 + RRF 融合排序
- 持久化语义记忆：基于 SeekDB，支持跨会话保留
- 遗忘曲线：30 天半衰期指数衰减 + 访问次数加权
- 自动事实提炼：LLM 自动从对话中提取用户偏好
- 增量写入：支持数据追加，无需全量重建

快速开始：
1. pip install -e .
2. 配置 .env 中的 API Key
3. python -m examples.demo         # 运行示例
4. python -m api.main              # 启动 API 服务
5. streamlit run frontend/app.py   # 启动前端界面

技术栈：
- LLM: OpenAI 兼容 API (SiliconFlow / DeepSeek / DashScope)
- Embedding: 硅基流动 BAAI/bge-m3 (1024 维)
- 向量数据库: SeekDB (嵌入式模式)
- API 框架: FastAPI
- 前端: Streamlit
"""

# 定义项目版本号
__version__ = "0.2.0"
