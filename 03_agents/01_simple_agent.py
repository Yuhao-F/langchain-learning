"""
=============================
01 - 智能体入门 (Agent Basics)
=============================

📖 本节学习目标：
    1. 什么是 AI Agent
    2. Agent 与 Chain 的区别
    3. 使用预构建的工具
    4. ReAct 循环的工作方式

Agent 是 LangChain 最强大的特性之一 —— 它让 LLM
不仅可以"说话"，还可以"做事"（调用工具、访问网络、执行代码）。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 什么是 Agent
# ════════════════════════════════════════════════════════════

def demo_agent_concept():
    """理解 Agent 的概念"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 什么是 Agent？")
    print("=" * 50)

    print("""
🤖 Chain vs Agent 的区别:

Chain（链）:
  你写死的执行流程：
    用户问题 → 检索文档 → 生成回答
  优点：可控、稳定、可预测
  缺点：死板，不能应对意外情况

Agent（智能体）:
  模型自己决定执行流程：
    用户问题 → 模型思考需要什么工具 → 调用工具 → 观察结果 → 继续行动...
  优点：灵活，能处理复杂任务
  缺点：不可预测，可能出错

💡 ReAct (Reason + Act) 循环:
  1. Thought: 模型思考"我需要什么信息？"
  2. Action: 选择一个工具并调用它
  3. Observation: 观察工具返回的结果
  4. 回到步骤 1 或给出最终答案

类比：
  Chain  = 流水线（每个步骤固定）
  Agent  = 一个员工（自主决策怎么做）
    """)


# ════════════════════════════════════════════════════════════
# 2. 创建计算器 Agent
# ════════════════════════════════════════════════════════════

def demo_calculator_agent():
    """创建带计算工具的 Agent"""
    print("\n" + "=" * 50)
    print("📌 示例 2: 计算器 Agent")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool

    # ── 步骤 1: 定义工具 ──────────────────────────────────
    # 工具就是 Agent 可以调用的"函数"
    # 使用 @tool 装饰器可以快速定义工具

    @tool
    def multiply(a: int, b: int) -> int:
        """将两个数相乘。"""
        return a * b

    @tool
    def add(a: int, b: int) -> int:
        """将两个数相加。"""
        return a + b

    @tool
    def divide(a: int, b: int) -> float:
        """将两个数相除。"""
        if b == 0:
            return "除数不能为0"
        return a / b

    @tool
    def subtract(a: int, b: int) -> int:
        """将两个数相减。"""
        return a - b

    print(f"🛠️  定义的工具:")
    for tool_fn in [multiply, add, divide, subtract]:
        print(f"  • {tool_fn.name}: {tool_fn.description}")

    # ── 步骤 2: 绑定工具到模型 ──────────────────────────
    # 这是新版 LangChain 推荐的方式
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = [multiply, add, divide, subtract]
    model_with_tools = model.bind_tools(tools)

    # ── 步骤 3: 让模型选择工具 ──────────────────────────
    messages = [
        ("human", "请计算 (25 * 13) + (48 / 3) 的结果"),
    ]

    try:
        response = model_with_tools.invoke(messages)
        print(f"\n📤 模型原始响应:")
        print(f"  内容: {response.content}")
        print(f"  Tool Calls:")

        if response.tool_calls:
            for tc in response.tool_calls:
                print(f"    - 工具: {tc['name']}")
                print(f"      参数: {tc['args']}")
        else:
            print("  模型直接回答了，没有调用工具")

    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 3. 完整的 Agent 执行循环
# ════════════════════════════════════════════════════════════

def demo_agent_execute():
    """完整的 Agent 执行循环"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 完整 Agent 执行循环")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage

    # ── 定义工具 ──────────────────────────────────────────
    @tool
    def get_weather(city: str) -> str:
        """获取指定城市的天气信息（模拟）"""
        weather_data = {
            "北京": "晴天，25°C，空气质量良好",
            "上海": "多云，28°C，湿度较高",
            "深圳": "阵雨，30°C，注意带伞",
            "杭州": "阴天，22°C，体感舒适",
        }
        return weather_data.get(city, f"抱歉，没有 {city} 的天气数据")

    @tool
    def calculate(expression: str) -> str:
        """计算数学表达式。传入的表达式必须是合法的数学公式。"""
        try:
            # 注意：在生产环境中应使用更安全的计算方式
            result = eval(expression)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {e}"

    tools = [get_weather, calculate]

    # ── 创建 Agent（使用官方 create_react_agent） ────────
    from langgraph.prebuilt import create_react_agent

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_react_agent(model, tools)

    print(f"🤖 Agent 已创建:")
    print(f"  工具: {[t.name for t in tools]}")

    # ── 运行 Agent ────────────────────────────────────────
    queries = [
        "北京的天气怎么样？",
        "计算 15 * 37 + 42 的结果",
    ]

    for query in queries:
        print(f"\n{'='*50}")
        print(f"❓ 用户: {query}")
        print(f"{'='*50}")

        try:
            messages = [HumanMessage(content=query)]
            result = agent.invoke({"messages": messages})

            print(f"\n📝 执行过程:")
            for msg in result["messages"]:
                role = type(msg).__name__
                content = msg.content if msg.content else "(工具调用)"
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    tc_info = ", ".join(
                        f"{tc['name']}({tc['args']})"
                        for tc in msg.tool_calls
                    )
                    print(f"  [{role}] 🛠️ {tc_info}")
                elif content != "(工具调用)":
                    print(f"  [{role}] {content[:100]}")

        except Exception as e:
            print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 4. 带记忆的 Agent
# ════════════════════════════════════════════════════════════

def demo_agent_with_memory():
    """带记忆的 Agent"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 带记忆的 Agent（多轮对话）")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, AIMessage
    from langgraph.prebuilt import create_react_agent

    # ── 简单的问候工具 ──────────────────────────────────
    @tool
    def get_greeting(name: str) -> str:
        """生成个性化的问候语。"""
        greetings = {
            "张三": "张三你好！欢迎回来！",
            "李四": "李四，今天过得怎么样？",
        }
        return greetings.get(name, f"你好，{name}！很高兴见到你！")

    tools = [get_greeting]
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    agent = create_react_agent(model, tools)

    # ── 多轮对话 ──────────────────────────────────────────
    # Agent 本身不保存状态，需要我们在每次调用时传入历史
    messages = []

    queries = [
        "你好，我的名字是张三",
        "我叫什么名字？",
        "请给我一个问候",
    ]

    for query in queries:
        print(f"\n{'─'*40}")
        print(f"👤 用户: {query}")

        messages.append(HumanMessage(content=query))

        try:
            result = agent.invoke({"messages": messages})

            # 记录 AI 回复到历史
            ai_msg = result["messages"][-1]
            messages.append(ai_msg)
            print(f"🤖 AI: {ai_msg.content}")

        except Exception as e:
            print(f"⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 5. Agent 类型概览
# ════════════════════════════════════════════════════════════

def demo_agent_types():
    """Agent 类型概览"""
    print("\n" + "=" * 50)
    print("📌 示例 5: Agent 类型概览")
    print("=" * 50)

    print("""
🧩 LangChain Agent 主要类型:

┌────────────────────┬──────────────────────────────────────┐
│ 类型                │ 说明                                  │
├────────────────────┼──────────────────────────────────────┤
│ ReAct Agent        │ 最常用。思考→行动→观察的循环           │
│                    │ langgraph.prebuilt.create_react_agent │
├────────────────────┼──────────────────────────────────────┤
│ Tool Calling Agent │ 模型原生支持工具调用（推荐）            │
│                    │ model.bind_tools(tools)               │
├────────────────────┼──────────────────────────────────────┤
│ OpenAI Tools Agent │ OpenAI 专用工具调用格式                │
│                    │ AgentExecutor + OpenAIToolsAgent       │
├────────────────────┼──────────────────────────────────────┤
│ Custom Agent       │ 自定义 prompt 和执行逻辑              │
│                    │ 适合需要精细控制的场景                  │
└────────────────────┴──────────────────────────────────────┘

LangGraph Agent（推荐）:
  LangChain 最新推出的 Agent 框架，基于图计算。
  比传统的 AgentExecutor 更灵活、更可控。

  pip install langgraph
  from langgraph.prebuilt import create_react_agent

什么时候用 Agent？
  ✅ 需要调用外部工具（搜索、计算、API）
  ✅ 任务需要多步推理
  ✅ 不确定具体需要什么步骤
  ❌ 简单问答 → 用 Chain 更稳定
  ❌ 高安全场景 → Agent 可能执行意外的操作
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   03 Agent 01 - 智能体入门")
    print("🌟" * 20)

    demo_agent_concept()
    demo_calculator_agent()
    demo_agent_execute()
    demo_agent_with_memory()
    demo_agent_types()

    print("\n" + "─" * 50)
    print("✅ 模块 01_simple_agent 执行完毕")
    print("📌 下一节: 02_custom_agent.py - 自定义工具与 Agent")
    print("─" * 50)


if __name__ == "__main__":
    run()
