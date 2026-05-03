"""
用户记忆管理模块

参考 easy-data-x-ai (code/D4/d4_3_with_memory.py, d4_4_memory_agent.py)，
实现基于 SeekDB 的持久化语义记忆系统：

核心设计：
- 语义记忆：存储用户事实和偏好到 SeekDB（持久化，跨会话保留）
- 遗忘曲线：使用时效性权重（30 天半衰期）+ 访问次数加权
- 精准投放：在有限 token 下，检索最相关的历史信息注入 System Prompt
- 自动提炼：用 LLM 从对话中自动提取关键事实存入记忆
"""

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from openai import OpenAI

from config import Config
from database.seekdb_client import get_seekdb_client, get_or_create_collection, hybrid_search


@dataclass
class UserMemory:
    """用户记忆数据结构"""
    user_id: str
    memory_type: str  # query, preference, analysis, feedback
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class UserProfile:
    """用户画像"""
    user_id: str
    preferences: Dict[str, Any] = field(default_factory=dict)
    frequently_analyzed_doc_types: List[str] = field(default_factory=list)
    common_risk_concerns: List[str] = field(default_factory=list)
    analysis_history: List[Dict[str, Any]] = field(default_factory=list)


class MemoryManager:
    """
    用户记忆管理模块

    基于 SeekDB 实现持久化语义记忆：
    - 记忆存储在 SeekDB 中，重启后依然有效
    - 使用语义检索在正确时机"想起"相关记忆
    - 使用时效性权重实现"遗忘曲线"（旧记忆自然降权）
    - 在有限 token 下精准投放最相关的历史信息
    """

    def __init__(self):
        self.client = get_seekdb_client()
        self.memory_collection = get_or_create_collection(
            self.client, Config.MEMORY_COLLECTION_NAME
        )
        self._profile_cache: Dict[str, UserProfile] = {}

        # 初始化 LLM（用于从对话中自动提炼事实）
        try:
            llm_config = Config.get_llm_config()
            self._llm = OpenAI(
                api_key=llm_config["api_key"],
                base_url=llm_config["base_url"],
            )
            self._llm_model = llm_config["model_name"]
            self._llm_temperature = 0.1
        except ValueError:
            self._llm = None
            self._llm_model = None
            self._llm_temperature = None

    # ============================================================
    # 记忆存储
    # ============================================================

    def add_memory(
        self,
        user_id: str,
        memory_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        添加用户记忆（持久化到 SeekDB）

        Args:
            user_id: 用户 ID
            memory_type: 记忆类型 (query, preference, analysis, feedback)
            content: 记忆内容
            metadata: 额外元数据
        """
        current_time = time.time()
        memory_id = f"memory_{user_id}_{int(current_time)}"

        self.memory_collection.add(
            ids=[memory_id],
            documents=[content],
            metadatas=[{
                "user_id": user_id,
                "memory_type": memory_type,
                "created_at": current_time,
                "access_count": 0,
                **(metadata or {}),
            }],
        )

    def add_query_memory(self, user_id: str, query: str, doc_type: Optional[str] = None):
        """添加查询记忆"""
        self.add_memory(
            user_id=user_id,
            memory_type="query",
            content=query,
            metadata={"doc_type": doc_type} if doc_type else {},
        )

    def add_analysis_memory(
        self,
        user_id: str,
        document_title: str,
        risk_summary: str,
        doc_type: str,
    ):
        """添加分析记忆"""
        content = f"分析了文档《{document_title}》，发现风险：{risk_summary}"
        self.add_memory(
            user_id=user_id,
            memory_type="analysis",
            content=content,
            metadata={"document_title": document_title, "doc_type": doc_type},
        )

    def add_preference_memory(self, user_id: str, preference: str, value: Any):
        """添加偏好记忆"""
        content = f"用户偏好：{preference} = {value}"
        self.add_memory(
            user_id=user_id,
            memory_type="preference",
            content=content,
            metadata={"preference_key": preference, "preference_value": str(value)},
        )

    # ============================================================
    # 记忆检索（带遗忘曲线）
    # ============================================================

    def search_memories(
        self,
        user_id: str,
        query: str,
        n_results: int = 5,
        memory_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        搜索用户记忆（带时效性权重）

        参考 easy-data-x-ai (d4_3) 的遗忘曲线实现：
        使用艾宾浩斯遗忘曲线简化版，30 天半衰期的指数衰减，
        加上访问次数奖励，使旧记忆自然降权。

        Args:
            user_id: 用户 ID
            query: 查询文本
            n_results: 返回结果数量
            memory_type: 过滤记忆类型

        Returns:
            搜索结果列表
        """
        where = {"user_id": user_id}
        if memory_type:
            where["memory_type"] = memory_type

        results = hybrid_search(
            collection=self.memory_collection,
            query=query,
            top_k=n_results,
            where=where,
        )

        # 应用时效性权重（遗忘曲线）
        current_time = time.time()
        weighted_memories = []
        for mem in results:
            meta = mem.get("metadata", {})
            created_at = meta.get("created_at", current_time)

            # 30 天半衰期的指数衰减
            age_days = (current_time - created_at) / 86400
            recency_weight = math.exp(-age_days / 30)

            # 访问次数奖励
            access_count = meta.get("access_count", 0)
            access_bonus = access_count * 0.1

            weight = recency_weight + access_bonus
            weighted_memories.append({**mem, "weight": weight})

        # 按权重排序
        weighted_memories.sort(key=lambda x: x.get("weight", 0), reverse=True)

        return weighted_memories[:n_results]

    def get_context_for_analysis(self, user_id: str, query: str) -> str:
        """
        获取分析上下文

        在有限 token 下，精准投放最相关的历史信息：
        1. 用户偏好
        2. 常分析的文档类型
        3. 语义相关的历史记录

        Args:
            user_id: 用户 ID
            query: 当前查询

        Returns:
            上下文字符串（可直接注入 System Prompt）
        """
        profile = self.get_user_profile(user_id)
        relevant_memories = self.search_memories(user_id, query, n_results=3)

        context_parts = []

        if profile.preferences:
            context_parts.append(f"用户偏好：{json.dumps(profile.preferences, ensure_ascii=False)}")

        if profile.frequently_analyzed_doc_types:
            context_parts.append(f"常分析的文档类型：{', '.join(profile.frequently_analyzed_doc_types)}")

        if relevant_memories:
            context_parts.append("相关历史记录：")
            for mem in relevant_memories[:3]:
                content = mem.get("content", "")
                context_parts.append(f"  - {content[:100]}{'...' if len(content) > 100 else ''}")

        return "\n".join(context_parts)

    # ============================================================
    # 用户画像
    # ============================================================

    def get_user_profile(self, user_id: str) -> UserProfile:
        """获取用户画像"""
        if user_id not in self._profile_cache:
            self._profile_cache[user_id] = UserProfile(user_id=user_id)
            self._update_user_profile(user_id)

        return self._profile_cache[user_id]

    def _update_user_profile(self, user_id: str):
        """从记忆库中更新用户画像"""
        # 搜索所有类型的记忆
        all_memories = self.search_memories(user_id, "用户偏好 文档类型 风险分析", n_results=20)

        profile = self._profile_cache.get(user_id, UserProfile(user_id=user_id))
        doc_types: Dict[str, int] = {}
        risk_concerns: List[str] = []

        for mem in all_memories:
            meta = mem.get("metadata", {})
            memory_type = meta.get("memory_type", "")

            if memory_type == "analysis":
                doc_type = meta.get("doc_type")
                if doc_type:
                    doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
                content = mem.get("content", "")
                if "风险" in content:
                    risk_concerns.append(content)

            elif memory_type == "preference":
                key = meta.get("preference_key")
                value = meta.get("preference_value")
                if key and value:
                    profile.preferences[key] = value

        profile.frequently_analyzed_doc_types = sorted(
            doc_types.keys(), key=lambda x: doc_types[x], reverse=True
        )[:5]
        profile.common_risk_concerns = risk_concerns[:10]

    # ============================================================
    # 自动提炼（用 LLM 从对话中提取事实）
    # ============================================================

    def extract_and_save_facts(
        self,
        user_id: str,
        user_input: str,
        assistant_reply: str,
    ) -> List[str]:
        """
        用 LLM 从对话中自动提炼关键事实并存入记忆

        参考 easy-data-x-ai (d4_3) 的实现：
        只提取明确的、关于用户的客观事实和偏好，
        不提取通用知识。

        Args:
            user_id: 用户 ID
            user_input: 用户输入
            assistant_reply: 助手回复

        Returns:
            提炼出的事实列表
        """
        if not self._llm:
            return []

        prompt = f"""从以下对话中提取关于用户的关键事实和偏好。
只提取明确的、关于这位用户的信息（身份、技术栈、偏好、经历、关注的法律领域等）。
不要提取通用知识。如果没有值得记录的用户信息，返回空列表。

对话：
用户：{user_input}
助手：{assistant_reply}

以 JSON 数组格式返回，每个元素是一条事实字符串。
如果没有值得记录的信息，返回：[]"""

        try:
            response = self._llm.chat.completions.create(
                model=Config.LLM_MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            content = response.choices[0].message.content.strip()

            # 解析 JSON
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]

            facts = json.loads(content)
            if not isinstance(facts, list):
                return []

            str_facts = []
            for f in facts:
                if isinstance(f, str):
                    str_facts.append(f)
                elif isinstance(f, dict):
                    if "value" in f and "fact" in f:
                        str_facts.append(f"{f['fact']}：{f['value']}")
                    else:
                        str_facts.append(str(f))

            # 存入记忆
            for fact in str_facts:
                self.add_memory(
                    user_id=user_id,
                    memory_type="preference",
                    content=fact,
                )

            return str_facts
        except Exception:
            return []

    def clear_user_memories(self, user_id: str):
        """清除用户记忆（仅清除缓存）"""
        if user_id in self._profile_cache:
            del self._profile_cache[user_id]
