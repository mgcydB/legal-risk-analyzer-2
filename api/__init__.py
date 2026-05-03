# 从当前包的 main 模块导入 FastAPI 应用实例
from .main import app

# 定义模块的公开接口
__all__ = ["app"]
