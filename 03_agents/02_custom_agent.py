"""
=============================
02 - 自定义工具与 Agent
=============================

📖 本节学习目标：
    1. 如何编写高质量的自定义工具
    2. 工具的错误处理
    3. 给工具添加缓存
    4. 构建实用的搜索助手

工具是 Agent 的"双手"—— 工具的质量直接决定了 Agent 的能力。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 工具定义详解
# ════════════════════════════════════════════════════════════
# LangChain 提供了多种定义工具的方式：
#   • @tool 装饰器    - 最简单，推荐
#   • BaseTool 继承   - 最灵活
#   • StructuredTool  - 函数式 + 结构验证
#   • Tool 类         - 最简单的类方式

def demo_tool_definition():
    """多种工具定义方式"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 多种工具定义方式")
    print("=" * 50)

    from langchain_core.tools import tool, BaseTool, StructuredTool
    from pydantic import BaseModel, Field
    from typing import Type

    # ── 方式 1: @tool 装饰器（推荐） ──────────────────────
    # 函数名 = 工具名，docstring = 工具描述，类型注解 = 参数模式
    @tool
    def search_database(query: str, limit: int = 5) -> str:
        """在知识库中搜索相关信息。"""
        # 这里只是一个模拟
        results = [
            f"结果1: 关于 {query} 的信息...",
            f"结果2: 更多关于 {query} 的内容...",
        ]
        return "\n".join(results[:limit])

    print(f"\n🔧 @tool 装饰器方式:")
    print(f"  名称: {search_database.name}")
    print(f"  描述: {search_database.description}")
    print(f"  参数: {search_database.args}")

    # ── 方式 2: StructuredTool（函数式 + 验证） ───────────
    def get_user_info(user_id: int, fields: list[str] = None) -> str:
        """获取用户信息。

        Args:
            user_id: 用户 ID
            fields: 需要获取的字段列表
        """
        mock_users = {
            1: {"name": "张三", "age": 25, "email": "zhangsan@example.com"},
            2: {"name": "李四", "age": 30, "email": "lisi@example.com"},
        }
        user = mock_users.get(user_id, {})
        if fields:
            user = {k: v for k, v in user.items() if k in fields}
        return str(user)

    user_tool = StructuredTool.from_function(
        func=get_user_info,
        name="get_user_info",
        description="根据用户 ID 获取用户信息",
    )

    print(f"\n🔧 StructuredTool 方式:")
    print(f"  名称: {user_tool.name}")
    print(f"  测试: {user_tool.invoke({'user_id': 1, 'fields': ['name']})}")

    # ── 方式 3: 继承 BaseTool（最灵活） ────────────────────
    class CurrentTimeTool(BaseTool):
        """获取当前时间的工具"""
        name: str = "current_time"
        description: str = "获取当前日期和时间"

        def _run(self) -> str:
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        async def _arun(self) -> str:
            """异步版本"""
            return self._run()

    time_tool = CurrentTimeTool()
    print(f"\n🔧 BaseTool 继承方式:")
    print(f"  名称: {time_tool.name}")
    print(f"  当前时间: {time_tool.invoke({})}")


# ════════════════════════════════════════════════════════════
# 2. 工具的错误处理
# ════════════════════════════════════════════════════════════

def demo_tool_error_handling():
    """工具的错误处理"""
    print("\n" + "=" * 50)
    print("📌 示例 2: 工具的错误处理")
    print("=" * 50)

    from langchain_core.tools import tool

    @tool
    def fetch_website(url: str) -> str:
        """获取网页内容。URL 必须以 https:// 开头。"""
        # 输入验证
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"无效的 URL: {url}。URL 必须以 http:// 或 https:// 开头。")

        if not url.count(".") >= 1:
            raise ValueError("无效的域名格式")

        # 模拟网络请求
        if "example.com" in url:
            return f"成功获取 {url} 的内容：这是一个示例网站。"

        return f"无法访问 {url}：连接超时"

    # ── 测试错误处理 ──────────────────────────────────────
    print(f"\n✅ 正常调用:")
    print(f"  {fetch_website.invoke({'url': 'https://example.com'})}")

    print(f"\n⚠️  异常调用（Agent 会重试或告知用户）:")
    try:
        fetch_website.invoke({"url": "not-a-url"})
    except ValueError as e:
        print(f"  捕获到错误: {e}")


# ════════════════════════════════════════════════════════════
# 3. 实用工具集：RAG 搜索引擎
# ════════════════════════════════════════════════════════════

def build_search_tools():
    """构建一套搜索相关的工具集"""
    from langchain_core.tools import tool

    # 模拟的知识库
    KNOWLEDGE_BASE = {
        "python": "Python 是一种高级编程语言，由 Guido van Rossum 创建。"
                  "它以简洁的语法和丰富的生态著称。",
        "langchain": "LangChain 是一个 LLM 应用开发框架，"
                     "由 Harrison Chase 创建。支持链式调用、Agent、RAG 等。",
        "machine learning": "机器学习是 AI 的一个分支，"
                           "让计算机从数据中学习。包括监督学习、无监督学习等。",
        "deep learning": "深度学习是机器学习的子集，"
                        "使用多层神经网络。在图像、语音等领域表现突出。",
    }

    @tool
    def search_knowledge(query: str) -> str:
        """搜索本地知识库。查询关键词可以是技术术语。"""
        query_lower = query.lower()
        results = []

        for keyword, content in KNOWLEDGE_BASE.items():
            if keyword in query_lower:
                results.append(f"[{keyword}] {content}")

        if results:
            return "\n\n".join(results)
        return f"没有找到与 '{query}' 相关的知识。"

    @tool
    def web_search(query: str) -> str:
        """模拟网络搜索。返回搜索结果摘要。"""
        # 在实际应用中，这里应该调用真实的搜索引擎 API
        # 比如 SerpAPI、Tavily、Bing Search 等
        mock_results = {
            "python": "Python 3.13 发布，带来多项性能改进...",
            "openai": "OpenAI 发布 GPT-5，推理能力大幅提升...",
            "news": "今日科技新闻：AI 领域多项突破...",
        }

        for keyword, result in mock_results.items():
            if keyword in query.lower():
                return f"搜索结果：{result}"

        return f"搜索完成。关于 '{query}' 有 0 条结果。"

    @tool
    def calculator(expression: str) -> str:
        """安全地计算数学表达式。支持 + - * / % ** 等运算。"""
        # 安全检查：只允许数学运算
        allowed_chars = set("0123456789+-*/.%() ")
        if not all(c in allowed_chars for c in expression):
            return "错误：表达式包含非法字符"

        try:
            # 使用安全的 eval
            result = eval(expression, {"__builtins__": {}}, {})
            return f"{expression} = {result}"
        except Exception as e:
            return f"计算错误: {e}"

    return [search_knowledge, web_search, calculator]


# ════════════════════════════════════════════════════════════
# 4. 构建知识问答助手
# ════════════════════════════════════════════════════════════

def demo_knowledge_assistant():
    """知识问答助手 Agent"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 知识问答助手")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
    from langgraph.prebuilt import create_react_agent

    tools = build_search_tools()
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_react_agent(model, tools)

    questions = [
        "什么是 Python？",
        "计算 (15 + 27) * 3 等于多少？",
        "搜索关于 OpenAI 的最新消息",
    ]

    for question in questions:
        print(f"\n{'─'*40}")
        print(f"👤 问: {question}")

        try:
            result = agent.invoke({
                "messages": [HumanMessage(content=question)]
            })

            # 展示执行过程
            for msg in result["messages"]:
                role = type(msg).__name__
                if msg.content and msg.content.strip():
                    print(f"  [{role}] {msg.content[:120]}")

        except Exception as e:
            print(f"⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 5. 工具设计原则
# ════════════════════════════════════════════════════════════

def demo_tool_design_principles():
    """工具设计原则"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 工具设计最佳实践")
    print("=" * 50)

    print("""
🎯 设计好的工具的关键原则:

1️⃣ 清晰的名称和描述
   ✅ "search_database: 在本地知识库中搜索技术文档"
   ❌ "func1: 执行操作"

2️⃣ 合适的参数类型
   使用类型注解让 Agent 知道应该传什么类型
   ✅ def search(query: str, limit: int = 10)
   ❌ def search(query, limit)

3️⃣ 详细的 docstring
   描述什么情况下使用这个工具
   描述返回结果的格式
   给出使用示例

4️⃣ 优雅的错误处理
   不要抛出未处理的异常
   返回有用的错误信息
   让 Agent 知道为什么失败了

5️⃣ 幂等性（可选但推荐）
   多次调用相同参数应返回相同结果
   这有助于 Agent 理解工具的行为

6️⃣ 输入验证
   检查参数合法性
   防止注入攻击（特别是 calculator 这类工具）

7️⃣ 返回结构化数据
   让 Agent 更容易解析结果
   可以用 JSON 格式返回复杂数据
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   03 Agent 02 - 自定义工具与 Agent")
    print("🌟" * 20)

    demo_tool_definition()
    demo_tool_error_handling()
    demo_knowledge_assistant()
    demo_tool_design_principles()

    print("\n" + "─" * 50)
    print("✅ Agent 模块全部完成！🎉")
    print("📌 进入下一章: 04_memory/ - 对话记忆")
    print("─" * 50)


if __name__ == "__main__":
    run()
