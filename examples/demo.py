"""
法律文件风险点分析系统 - 示例代码 (v0.2.0)

演示 Agentic RAG、混合检索、持久化记忆等核心功能。

运行方式：
    cd legal-risk-analyzer
    python -m examples.demo
"""

# 导入操作系统接口模块
import os
# 导入系统相关模块
import sys

# 将项目根目录添加到模块搜索路径（确保可以导入其他模块）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入法律风险 Agent
from agent import LegalRiskAgent
# 导入法律风险分析器
from analyzer import LegalRiskAnalyzer


def example_analyze_document():
    """示例 1: 分析法律文档（模式匹配 + LLM 深度分析）"""
    print("=" * 60)
    print("示例 1: 分析法律文档")
    print("=" * 60)

    # 定义示例合同文本
    sample_contract = """
    甲方：ABC科技有限公司
    乙方：XYZ咨询公司

    技术服务合同

    第一条 服务内容
    甲方委托乙方提供技术咨询服务，服务期限为一年。

    第二条 服务费用
    甲方应向乙方支付服务费用人民币50万元，于合同签订后三日内支付。

    第三条 违约责任
    乙方未按约定提供服务的，应退还全部服务费用。

    第四条 争议解决
    本合同发生争议时，双方应友好协商解决。
    """

    # 创建分析器实例
    analyzer = LegalRiskAnalyzer()

    # 分析示例合同
    result = analyzer.analyze_document(
        content=sample_contract,
        doc_type="contract",
        title="技术服务合同示例",
        user_id="demo_user",
    )

    # 打印分析结果
    print(f"\n文档标题: {result.document_title}")
    print(f"文档类型: {result.doc_type}")
    print(f"风险点数量: {len(result.risk_points)}")

    print("\n识别的风险点:")
    for i, rp in enumerate(result.risk_points, 1):
        print(f"\n  风险 {i}: {rp.risk_type}")
        print(f"    严重程度: {rp.severity.value}")
        print(f"    描述: {rp.description}")
        if rp.legal_basis:
            print(f"    法律依据: {rp.legal_basis}")
        if rp.suggestions:
            print(f"    建议: {rp.suggestions}")

    print(f"\n风险摘要: {result.summary}")


def example_answer_question():
    """示例 2: 回答法律问题（基于混合检索）"""
    print("\n" + "=" * 60)
    print("示例 2: 回答法律问题（混合检索）")
    print("=" * 60)

    analyzer = LegalRiskAnalyzer()
    question = "合同中违约责任条款应该如何约定？"
    print(f"\n问题: {question}")

    # 基于知识库检索回答法律问题
    answer = analyzer.answer_question(
        query=question,
        user_id="demo_user",
    )

    print(f"\n回答:\n{answer}")


def example_add_to_knowledge_base():
    """示例 3: 添加文档到知识库（增量写入）"""
    print("\n" + "=" * 60)
    print("示例 3: 添加文档到知识库（增量写入）")
    print("=" * 60)

    analyzer = LegalRiskAnalyzer()

    # 定义示例法律条文
    sample_law = """
    中华人民共和国民法典

    第四百六十九条 当事人订立合同，可以采用书面形式、口头形式或者其他形式。
    书面形式是合同书、信件、电报、电传、传真等可以有形地表现所载内容的形式。

    第四百七十条 合同的内容由当事人约定，一般包括下列条款：
    （一）当事人的姓名或者名称和住所；
    （二）标的；
    （三）数量；
    （四）质量；
    （五）价款或者报酬；
    （六）履行期限、地点和方式；
    （七）违约责任；
    （八）解决争议的方法。

    第五百七十七条 当事人一方不履行合同义务或者履行合同义务不符合约定的，
    应当承担继续履行、采取补救措施或者赔偿损失等违约责任。
    """

    # 添加法律条文到知识库
    count = analyzer.add_text_to_knowledge_base(
        content=sample_law,
        doc_id="civil_code_contract",
        doc_type="law",
        title="民法典合同编",
    )

    print(f"\n成功添加 {count} 个文本块到知识库")
    print("提示：增量写入模式，重复添加不会产生重复数据")


def example_agent_chat():
    """示例 4: 与 Agent 对话（Agentic RAG）"""
    print("\n" + "=" * 60)
    print("示例 4: Agent 对话（Agentic RAG）")
    print("=" * 60)
    print("Agent 会自主判断是否需要调用工具检索知识库\n")

    # 创建 Agent 实例
    agent = LegalRiskAgent(user_id="demo_user")

    # 场景 1：Agent 会调用 analyze_document 工具
    messages = [
        "你好，请介绍一下你能做什么？",
        "帮我分析一份合同的风险：甲方委托乙方提供技术服务，费用50万，未约定违约责任。",
    ]

    # 模拟对话
    for msg in messages:
        print(f"\n用户: {msg}")
        response = agent.chat(msg)
        print(f"Agent: {response[:300]}{'...' if len(response) > 300 else ''}")


def example_memory_system():
    """示例 5: 记忆系统（持久化 + 遗忘曲线）"""
    print("\n" + "=" * 60)
    print("示例 5: 记忆系统（持久化 + 遗忘曲线）")
    print("=" * 60)

    from memory import MemoryManager

    # 创建记忆管理器实例
    mm = MemoryManager()

    # 添加分析记忆
    mm.add_analysis_memory(
        user_id="demo_user",
        document_title="技术服务合同",
        risk_summary="发现 3 个风险点",
        doc_type="contract",
    )
    # 添加偏好记忆
    mm.add_preference_memory(
        user_id="demo_user",
        preference="关注领域",
        value="合同纠纷",
    )

    # 检索记忆
    results = mm.search_memories("demo_user", "合同风险", n_results=3)
    print(f"\n检索到 {len(results)} 条相关记忆:")
    for r in results:
        weight = r.get("weight", 0)
        print(f"  - [{weight:.2f}] {r.get('content', '')[:80]}")

    # 获取用户画像
    profile = mm.get_user_profile("demo_user")
    print(f"\n用户画像:")
    print(f"  偏好: {profile.preferences}")
    print(f"  常分析文档类型: {profile.frequently_analyzed_doc_types}")


def main():
    """运行所有示例"""
    print("法律文件风险点分析系统 v0.2.0 - 示例演示")
    print("架构: Agentic RAG + 混合检索 + 持久化记忆")
    print("=" * 60)

    try:
        # 依次运行所有示例
        example_analyze_document()
        example_answer_question()
        example_add_to_knowledge_base()
        example_agent_chat()
        example_memory_system()

        print("\n" + "=" * 60)
        print("所有示例运行完毕！")
        print("=" * 60)
    except Exception as e:
        print(f"\n错误: {e}")
        print("\n请确保已正确配置 .env 文件中的 API Key")
        import traceback
        traceback.print_exc()


# 当直接运行此文件时，执行 main 函数
if __name__ == "__main__":
    main()
