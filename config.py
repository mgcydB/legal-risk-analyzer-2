"""
配置管理模块

职责：统一管理系统的所有配置项（API Key、模型名称、数据库路径等）
参考 easy-data-x-ai 项目的简洁配置模式，
从 .env 文件加载 API 配置，支持多 LLM 提供商切换。
"""

# 导入标准库 os 用于读取环境变量
import os
# 导入 pathlib.Path 用于处理文件路径
from pathlib import Path

# 从 python-dotenv 导入 load_dotenv，用于加载 .env 文件中的环境变量
from dotenv import load_dotenv

# 加载 .env 文件（从项目根目录）
# load_dotenv 会将 .env 中的键值对注入到 os.environ 中
env_path = Path(__file__).parent / '.env'
load_dotenv(env_path)


# 统一配置管理类（单例模式，通过类方法访问）
class Config:
    """
    统一配置管理（单例模式，通过类方法访问）

    支持三种 LLM 后端（优先级从高到低）：
    - SiliconFlow（默认，用于 DeepSeek 等模型，兼容 OpenAI API 格式）
    - DashScope（阿里云，用于 Qwen 等模型）
    - OpenAI（标准 OpenAI API）

    使用方式：
        Config.get_llm_config()      -> 获取 LLM 配置 (dict)
        Config.get_embedding_config() -> 获取 Embedding 配置 (dict)
        Config.check_config()        -> 检查配置是否完整
    """

    # ============================================================
    # SiliconFlow 配置（默认 LLM 后端）
    # 用于 DeepSeek-V3 等模型，兼容 OpenAI API 格式
    # 注册地址: https://cloud.siliconflow.cn/
    # ============================================================
    SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
    SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")

    # ============================================================
    # 阿里云 DashScope 配置（备选 LLM 后端）
    # 用于 Qwen 等模型（通义千问系列）
    # ============================================================
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
    DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    # ============================================================
    # DeepSeek 配置（备选，直连 DeepSeek 官方 API）
    # 不经过第三方中转，延迟更低但仅支持 DeepSeek 模型
    # ============================================================
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    # ============================================================
    # Embedding 配置（硅基流动 BAAI/bge-m3）
    # bge-m3 是目前中文效果最好的开源 Embedding 模型之一
    # 输出维度: 1024 维向量
    # ============================================================
    EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", os.getenv("SILICONFLOW_API_KEY", ""))
    EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    EMBEDDING_DIMS = int(os.getenv("EMBEDDING_DIMS", "1024"))  # bge-m3 的输出维度

    # ============================================================
    # LLM 模型配置
    # ============================================================
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "deepseek-ai/DeepSeek-V3")  # 默认使用 DeepSeek-V3
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))  # 低温度 = 更确定性的输出（法律分析需要精确）

    # ============================================================
    # SeekDB 配置（本地嵌入式向量数据库）
    # 数据以文件形式存储在本地磁盘，无需外部数据库服务
    # ============================================================
    SEEKDB_DIR = os.getenv("SEEKDB_DIR", "./data/seekdb_legal")  # 数据库存储目录
    SEEKDB_NAME = os.getenv("SEEKDB_NAME", "legal_risk")         # 数据库名称

    # ============================================================
    # Collection 名称配置（SeekDB 中的集合命名）
    # 每个 Collection 相当于一张"表"，存储不同类型的数据
    # ============================================================
    LEGAL_COLLECTION_NAME = os.getenv("LEGAL_COLLECTION_NAME", "legal_documents")   # 存储法律文档
    RISK_COLLECTION_NAME = os.getenv("RISK_COLLECTION_NAME", "risk_knowledge")       # 存储风险知识
    MEMORY_COLLECTION_NAME = os.getenv("MEMORY_COLLECTION_NAME", "legal_memories")    # 存储用户记忆

    @classmethod
    def get_llm_config(cls) -> dict:
        """
        获取 LLM 配置（自动选择可用的后端）

        优先级：SiliconFlow > DeepSeek > DashScope
        自动选择已配置 API Key 的提供商，
        无需手动指定用哪个后端。

        Returns:
            dict: 包含 base_url, api_key, model_name 的配置字典

        Raises:
            ValueError: 当三个后端都没有配置 API Key 时
        """
        # 优先使用 SiliconFlow（支持 DeepSeek-V3 等多模型，生态丰富）
        if cls.SILICONFLOW_API_KEY and cls.SILICONFLOW_API_KEY != "YOUR_API_KEY":
            return {
                "base_url": cls.SILICONFLOW_BASE_URL,
                "api_key": cls.SILICONFLOW_API_KEY,
                "model_name": cls.LLM_MODEL_NAME,
            }
        # 其次使用 DeepSeek 直连（官方 API，延迟最低）
        if cls.DEEPSEEK_API_KEY:
            return {
                "base_url": cls.DEEPSEEK_BASE_URL,
                "api_key": cls.DEEPSEEK_API_KEY,
                "model_name": os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-v4-flash"),
            }
        # 最后使用 DashScope（阿里云 Qwen 模型）
        if cls.DASHSCOPE_API_KEY:
            return {
                "base_url": cls.DASHSCOPE_BASE_URL,
                "api_key": cls.DASHSCOPE_API_KEY,
                "model_name": "qwen-plus",
            }
        raise ValueError(
            "未配置任何 LLM API Key。请在 .env 文件中设置以下之一：\n"
            "  SILICONFLOW_API_KEY / DEEPSEEK_API_KEY / DASHSCOPE_API_KEY"
        )

    @classmethod
    def get_embedding_config(cls) -> dict:
        """
        获取 Embedding 模型配置

        Embedding 模型负责将文本转换为向量（数字数组），
        用于语义搜索和相似度计算。

        Returns:
            dict: 包含 base_url, api_key, model_name, dims 的配置字典

        Raises:
            ValueError: 未配置 Embedding API Key 时
        """
        if not cls.EMBEDDING_API_KEY or cls.EMBEDDING_API_KEY == "YOUR_API_KEY":
            raise ValueError("未配置 Embedding API Key。请在 .env 文件中设置 EMBEDDING_API_KEY 或 SILICONFLOW_API_KEY")
        return {
            "base_url": cls.EMBEDDING_BASE_URL,
            "api_key": cls.EMBEDDING_API_KEY,
            "model_name": cls.EMBEDDING_MODEL_NAME,
            "dims": cls.EMBEDDING_DIMS,
        }

    @classmethod
    def check_config(cls):
        """
        检查 API Key 是否已配置（启动时诊断用）

        打印当前配置状态，帮助用户快速定位缺失的配置项。

        Returns:
            bool: 所有必需配置都已存在返回 True，否则 False
        """
        issues = []
        if not cls.SILICONFLOW_API_KEY or cls.SILICONFLOW_API_KEY == "YOUR_API_KEY":
            if not cls.DEEPSEEK_API_KEY:
                issues.append("LLM: 未配置 SILICONFLOW_API_KEY 或 DEEPSEEK_API_KEY")
        if not cls.EMBEDDING_API_KEY or cls.EMBEDDING_API_KEY == "YOUR_API_KEY":
            issues.append("Embedding: 未配置 EMBEDDING_API_KEY 或 SILICONFLOW_API_KEY")
        if issues:
            print("配置检查结果：")
            for issue in issues:
                print(f"  ⚠ {issue}")
            return False
        return True


# 当直接运行此文件时，打印当前配置状态（用于调试）
if __name__ == "__main__":
    print("当前配置状态:")
    cfg = Config()
    llm_cfg = Config.get_llm_config() if Config.check_config() else {}
    print(f"  LLM 后端: {llm_cfg.get('base_url', '未配置')}")
    print(f"  LLM 模型: {llm_cfg.get('model_name', '未配置')}")
    emb_cfg = Config.get_embedding_config()
    print(f"  Embedding 模型: {emb_cfg.get('model_name', '未配置')}")
    print(f"  SeekDB 数据目录: {cfg.SEEKDB_DIR}")
