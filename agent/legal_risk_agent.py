"""
法律风险分析 Agent 模块

参考 easy-data-x-ai (code/D3/d3_2_agentic_rag.py) 的 Agentic RAG 模式：
- 使用原生 OpenAI Tool Use（而非 LangChain 封装）
- Agent 自主决定是否调用工具检索知识库
- 支持多工具调用和多轮工具交互
- 精准的 Tool Description 让 Agent 在正确时机调用正确工具
"""

# 导入 JSON 模块用于解析工具参数
import json
# 导入类型提示工具
from typing import Any, Dict, List, Optional

# 导入 OpenAI 客户端用于调用 LLM API
from openai import OpenAI

# 导入项目配置类
from config import Config
# 导入法律风险分析器和结果类型
from analyzer import LegalRiskAnalyzer, AnalysisResult
# 导入法律知识库
from knowledge_base import LegalKnowledgeBase
# 导入记忆管理器
from memory import MemoryManager


class LegalRiskAgent:
    """
    法律风险分析 Agent

    基于 Agentic RAG 架构：
    1. Agent 自主判断是否需要检索知识库
    2. 支持多工具调用和链式推理
    3. 整合记忆系统实现个性化分析
    4. 基于混合检索提供高质量上下文

    与传统 RAG 的区别：
    - 传统 RAG：每次都查知识库 -> 浪费资源，无关查询也检索
    - Agentic RAG：Agent 自主判断 -> 按需检索，更高效
    """

    def __init__(self, user_id: Optional[str] = None):
        # 从配置中读取 LLM 配置
        llm_config = Config.get_llm_config()
        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            api_key=llm_config["api_key"],
            base_url=llm_config["base_url"],
        )
        # 记录当前使用的模型名称
        self.model = llm_config["model_name"]
        # 记录当前用户 ID（用于记忆系统）
        self.user_id = user_id

        # 初始化核心组件：分析器、知识库、记忆管理器
        self.analyzer = LegalRiskAnalyzer()
        self.knowledge_base = LegalKnowledgeBase()
        self.memory_manager = MemoryManager()

        # 定义 Agent 可调用的工具列表（原生 OpenAI Tool Use 格式）
        # 参考 easy-data-x-ai (d3_4_production.py)：工具描述越清晰，Agent 决策越准确
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "analyze_document",
                    "description": (
                        "分析法律文档中的风险点。当用户要求分析合同、法规、协议等法律文档时使用。"
                        "输入文档内容和类型，返回风险点列表、严重程度评估和修改建议。"
                        "文档类型包括：contract(合同)、law(法律)、regulation(法规)、judgment(判决书)等。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "文档文本内容"},
                            "doc_type": {"type": "string", "description": "文档类型：contract/law/regulation/judgment/other", "default": "contract"},
                            "title": {"type": "string", "description": "文档标题", "default": "未命名文档"},
                        },
                        "required": ["content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": (
                        "从法律知识库中检索相关信息。"
                        "当用户询问法律条款、风险类型、法规内容、合规要求等问题时使用。"
                        "查询文本应尽量保留用户问题中的关键词和专有名词（如法律条文编号、风险类型名称）。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "用于检索知识库的查询文本，应保留关键词和专有名词"},
                            "doc_type": {"type": "string", "description": "过滤文档类型（可选）", "default": None},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_document",
                    "description": (
                        "将法律文档添加到知识库中。当用户要求上传或保存法律文档、法规条文时使用。"
                        "添加后文档将可用于后续检索和分析。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "文档文本内容"},
                            "doc_id": {"type": "string", "description": "文档唯一标识"},
                            "doc_type": {"type": "string", "description": "文档类型", "default": "contract"},
                            "title": {"type": "string", "description": "文档标题", "default": None},
                        },
                        "required": ["content", "doc_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "answer_legal_question",
                    "description": (
                        "回答法律相关问题。当用户提出法律咨询、合同条款解读、法律风险评估等问题时使用。"
                        "会基于知识库检索结果生成专业回答。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "用户的法律问题"},
                            "doc_type": {"type": "string", "description": "过滤文档类型（可选）", "default": None},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_user_profile",
                    "description": (
                        "获取当前用户的画像和历史偏好信息。"
                        "当需要了解用户的背景、常分析的文档类型、关注的风险领域时使用。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            },
        ]

        # System Prompt（程序记忆）
        self.system_prompt = """你是一位专业的法律风险分析助手，具备以下能力：

1. **文档风险分析**：识别合同、法规等文档中的风险点，评估严重程度
2. **法律知识检索**：从知识库中检索相关法律知识和法规条文
3. **知识库管理**：帮助用户添加和管理法律文档
4. **法律咨询**：提供专业的法律问题解答

行为准则：
- 根据用户的问题类型，选择最合适的工具来回答
- 如果用户要求分析文档，使用 analyze_document 工具
- 如果用户询问法律知识，先用 search_knowledge_base 检索，再基于检索结果回答
- 如果用户提出法律问题，使用 answer_legal_question 工具
- 对于闲聊或常识性问题，直接回答即可，无需调用工具
- 回答时使用中文，保持专业和准确
- 引用具体法律条文时，注明出处"""

    def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        """执行工具调用（根据工具名路由到对应的处理逻辑）"""
        # 根据工具名分发到对应的处理函数
        if tool_name == "analyze_document":
            result = self.analyzer.analyze_document(
                content=arguments["content"],
                doc_type=arguments.get("doc_type", "contract"),
                title=arguments.get("title", "未命名文档"),
                user_id=self.user_id,
            )
            # 格式化输出
            output = f"## 文档分析结果\n\n"
            output += f"**文档标题**: {result.document_title}\n"
            output += f"**文档类型**: {result.doc_type}\n"
            output += f"**风险点数量**: {len(result.risk_points)}\n\n"
            if result.risk_points:
                output += "### 识别的风险点\n\n"
                for i, rp in enumerate(result.risk_points, 1):
                    output += f"**风险 {i}**: {rp.risk_type} (严重程度: {rp.severity.value})\n"
                    output += f"- 描述: {rp.description}\n"
                    output += f"- 位置: {rp.location}\n"
                    if rp.legal_basis:
                        output += f"- 法律依据: {rp.legal_basis}\n"
                    if rp.suggestions:
                        output += f"- 建议: {rp.suggestions}\n"
                    output += "\n"
            if result.summary:
                output += f"### 风险摘要\n\n{result.summary}\n\n"
            if result.recommendations:
                output += "### 总体建议\n\n"
                for rec in result.recommendations:
                    output += f"- {rec}\n"
            return output

        elif tool_name == "search_knowledge_base":
            results = self.knowledge_base.search(
                query=arguments["query"],
                n_results=5,
                doc_type=arguments.get("doc_type"),
            )
            if not results:
                return "知识库中未找到相关内容。"
            output = f"检索到 {len(results)} 条相关内容：\n\n"
            for i, r in enumerate(results, 1):
                title = r.get("metadata", {}).get("title", "未知")
                content = r.get("content", "")[:500]
                output += f"[结果 {i}] 来源: {title}\n{content}\n\n"
            return output

        elif tool_name == "add_document":
            count = self.analyzer.add_text_to_knowledge_base(
                content=arguments["content"],
                doc_id=arguments["doc_id"],
                doc_type=arguments.get("doc_type", "contract"),
                title=arguments.get("title"),
            )
            return f"成功添加文档，共 {count} 个文本块已存入知识库。"

        elif tool_name == "answer_legal_question":
            answer = self.analyzer.answer_question(
                query=arguments["query"],
                user_id=self.user_id,
                doc_type=arguments.get("doc_type"),
            )
            return answer

        elif tool_name == "get_user_profile":
            if not self.user_id:
                return "未设置用户 ID，无法获取用户画像。"
            profile = self.memory_manager.get_user_profile(self.user_id)
            output = f"## 用户画像 ({profile.user_id})\n\n"
            if profile.preferences:
                output += f"**偏好**: {json.dumps(profile.preferences, ensure_ascii=False)}\n"
            if profile.frequently_analyzed_doc_types:
                output += f"**常分析的文档类型**: {', '.join(profile.frequently_analyzed_doc_types)}\n"
            if profile.common_risk_concerns:
                output += f"**关注的风险领域**: {len(profile.common_risk_concerns)} 条记录\n"
            return output

        else:
            return f"未知工具: {tool_name}"

    def chat(self, message: str) -> str:
        """
        与 Agent 对话（Agentic RAG 模式）

        参考 easy-data-x-ai (d3_2) 的实现：
        1. Agent 自主判断是否需要调用工具
        2. 如果需要，执行工具调用并将结果反馈给 Agent
        3. Agent 基于工具结果生成最终回答
        4. 支持多轮工具调用

        Args:
            message: 用户消息

        Returns:
            Agent 回复
        """
        # 构建系统提示词，如果有用户 ID 则注入个性化记忆上下文
        system_content = self.system_prompt
        if self.user_id:
            # 从记忆管理器获取与该查询相关的用户上下文
            memory_context = self.memory_manager.get_context_for_analysis(
                self.user_id, message
            )
            if memory_context:
                # 将记忆上下文追加到系统提示词中
                system_content += f"\n\n你对当前用户有以下了解：\n{memory_context}\n请根据以上信息提供个性化的回答。"

        # 初始化对话消息列表
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": message},
        ]

        # Agentic RAG 主循环（支持多轮工具调用，最多 3 轮防止无限循环）
        max_tool_rounds = 3
        for _ in range(max_tool_rounds):
            # 调用 LLM，传入工具定义，让 Agent 自主决定是否调用工具
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                temperature=Config.LLM_TEMPERATURE,
            )
            choice = response.choices[0]
            assistant_message = choice.message

            # Agent 决定不调用工具，直接回答
            if not assistant_message.tool_calls:
                # 自动提炼对话中的事实并保存到记忆系统
                if self.user_id:
                    self.memory_manager.extract_and_save_facts(
                        self.user_id, message, assistant_message.content
                    )
                return assistant_message.content

            # Agent 决定调用工具，将工具调用请求加入对话历史
            messages.append(assistant_message)

            # 遍历所有工具调用请求，执行工具并收集结果
            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                try:
                    # 解析工具调用参数（JSON 格式）
                    arguments = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}

                try:
                    # 执行工具调用
                    tool_result = self._execute_tool(tool_name, arguments)
                except Exception as e:
                    # 捕获工具执行异常，返回错误信息
                    tool_result = f"工具执行错误: {str(e)}"

                # 将工具执行结果以 tool 角色加入对话历史
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                })

        # 超过最大轮次，进行最终总结性回复
        final_response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=Config.LLM_TEMPERATURE,
        )
        return final_response.choices[0].message.content

    def analyze_document(
        self,
        content: str,
        doc_type: str = "contract",
        title: str = "未命名文档",
    ) -> AnalysisResult:
        """直接分析文档（不经过 Agent 决策，直接调用分析器）"""
        return self.analyzer.analyze_document(
            content=content,
            doc_type=doc_type,
            title=title,
            user_id=self.user_id,
        )

    def answer_question(self, query: str, doc_type: Optional[str] = None) -> str:
        """直接回答法律问题（绕过 Agent 直接调用分析器的问答功能）"""
        return self.analyzer.answer_question(
            query=query,
            user_id=self.user_id,
            doc_type=doc_type,
        )

    def add_document(
        self,
        content: str,
        doc_id: str,
        doc_type: str = "contract",
        title: Optional[str] = None,
    ) -> int:
        """添加文档到知识库（直接调用分析器的知识库添加功能）"""
        return self.analyzer.add_text_to_knowledge_base(
            content=content,
            doc_id=doc_id,
            doc_type=doc_type,
            title=title,
        )

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息（返回知识库和记忆系统的当前状态）"""
        return self.analyzer.get_stats()
