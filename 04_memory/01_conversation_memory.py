"""
=============================
01 - 对话记忆 (Conversation Memory)
=============================

📖 本节学习目标：
    1. LLM 为什么需要记忆
    2. 各种 Memory 类型的对比
    3. 如何在链和 Agent 中使用记忆
    4. 记忆的持久化

LLM 本身是无状态的（每次调用都是独立的对话），
Memory 组件让 LLM 能够"记住"之前的对话内容。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 为什么需要记忆
# ════════════════════════════════════════════════════════════

def demo_why_memory():
    """为什么需要记忆"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 为什么需要记忆？")
    print("=" * 50)

    print("""
🧠 LLM 的本质问题：

每次调用模型，都是"全新"的对话
模型不记得之前说过什么

❌ 没有记忆:
  用户: 我叫小明
  AI: 你好！
  用户: 我叫什么名字？
  AI: 抱歉，我不知道你的名字。 ← 忘了！

✅ 有记忆:
  用户: 我叫小明
  AI: 你好小明！
  用户: 我叫什么名字？
  AI: 你叫小明！ ← 还记得！

记忆的实现方式：
  1. 把历史对话拼到 prompt 里（最简单）
  2. 对历史对话做摘要（省 token）
  3. 用向量存储检索相关历史（适合超长对话）
    """)


# ════════════════════════════════════════════════════════════
# 2. ConversationBufferMemory（完整缓冲记忆）
# ════════════════════════════════════════════════════════════

def demo_buffer_memory():
    """ConversationBufferMemory 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 2: ConversationBufferMemory（完整历史）")
    print("=" * 50)

    # ⚠️ 注意：LangChain 新版推荐手动管理消息历史
    # 而不是使用旧版的 Memory 类
    # 这里同时展示两种方式

    # ── 方式 1（推荐）：手动管理消息历史 ─────────────────
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_openai import ChatOpenAI

    # 手动维护消息列表
    chat_history = []
    model = ChatOpenAI(model="gpt-4o-mini")

    # 使用 MessagesPlaceholder 在 prompt 中插入历史
    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    def chat_with_history(user_input: str):
        """带历史记录的对话函数"""
        nonlocal chat_history

        # 调用模型
        messages = prompt.format_messages(
            history=chat_history,
            input=user_input,
        )

        response = model.invoke(messages)

        # 更新历史
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response.content))

        return response.content

    # 测试对话
    print("\n💬 多轮对话（手动管理历史）:")
    queries = [
        "你好！我的名字是张三",
        "我是一名 Python 开发者",
        "我叫什么名字？",
        "我的职业是什么？",
    ]

    for q in queries:
        print(f"\n  👤: {q}")
        answer = chat_with_history(q)
        print(f"  🤖: {answer}")

    # ── 方式 2（旧版）：使用 ConversationBufferMemory ────
    print("\n" + "─" * 40)
    print("📦 旧版 Memory 类（了解即可）:")

    try:
        from langchain.memory import ConversationBufferMemory
        from langchain.chains import ConversationChain

        memory = ConversationBufferMemory()
        conversation = ConversationChain(
            llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
            memory=memory,
            verbose=False,  # 设为 True 可以看到完整提示
        )

        print(f"\n  👤: 我的名字是李四")
        r1 = conversation.invoke("我的名字是李四")
        print(f"  🤖: {r1['response'][:50]}...")

        print(f"\n  👤: 我叫什么名字？")
        r2 = conversation.invoke("我叫什么名字？")
        print(f"  🤖: {r2['response'][:50]}...")

        # 查看记忆内容
        print(f"\n📝 记忆内容:")
        print(f"  {memory.buffer[:100]}...")

    except Exception as e:
        print(f"\n  ⚠️  旧版 Memory 出错了 (这不影响学习)")


# ════════════════════════════════════════════════════════════
# 3. ConversationSummaryMemory（摘要记忆）
# ════════════════════════════════════════════════════════════
# 当对话很长时，把所有历史都放进 prompt 会浪费大量 token。
# 摘要记忆会自动对历史生成摘要，只保留关键信息。

def demo_summary_memory():
    """ConversationSummaryMemory 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 摘要记忆（节省 Token）")
    print("=" * 50)

    from langchain_core.messages import HumanMessage, AIMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini")

    # 模拟长对话 → 手动摘要
    print("""
📝 摘要记忆的原理：

对话很长时，把所有历史都塞进 prompt 很浪费 token。
解决方案：LLM 自动对历史生成摘要。

原始历史:
  用户: 我喜欢编程
  AI: 很好！你学什么语言？
  用户: Python 和 JavaScript
  AI: 很棒的选择！
  用户: 我住在北京
  AI: 北京是个好城市

摘要:
  用户喜欢 Python 和 JavaScript 编程，居住在北京。

优点:
  ✅ 大幅减少 token 使用
  ✅ 保留关键信息
  ❌ 可能丢失细节

适用场景:
  长对话、需要节省 API 费用、只需要记住大概信息
    """)


# ════════════════════════════════════════════════════════════
# 4. ConversationBufferWindowMemory（窗口记忆）
# ════════════════════════════════════════════════════════════

def demo_window_memory():
    """窗口记忆 - 只记住最近几轮"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 窗口记忆（只记最近）")
    print("=" * 50)

    print("""
🪟 窗口记忆 (ConversationBufferWindowMemory):

只记住最近 K 轮对话，更早的自动丢弃。

k=2:
  [忽略]  用户: 我叫小明             ← 已被遗忘
  [忽略]  用户: 我住在北京            ← 已被遗忘
  [记住]  用户: 我养了一只猫          ← 窗口内
  [记住]  用户: 我的猫叫什么名字？    ← 窗口内

优点:
  ✅ Token 使用量可控
  ✅ 避免无关历史干扰
  ❌ 会遗忘较早的信息

什么时候用:
  • 对话不需要长期记忆
  • API 预算有限
  • 需要稳定的响应时间
    """)


# ════════════════════════════════════════════════════════════
# 5. 在 Agent 中使用记忆
# ════════════════════════════════════════════════════════════

def demo_agent_with_memory():
    """在 Agent 中使用记忆"""
    print("\n" + "=" * 50)
    print("📌 示例 5: Agent 中集成记忆")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, AIMessage
    from langgraph.prebuilt import create_react_agent
    from langgraph.checkpoint.memory import MemorySaver

    # ── 定义工具 ──────────────────────────────────────────
    @tool
    def get_user_info(name: str) -> str:
        """获取用户信息。传入用户名，返回用户信息。"""
        user_db = {
            "张三": "年龄: 25, 职业: 程序员, 爱好: 编程",
            "李四": "年龄: 30, 职业: 设计师, 爱好: 画画",
        }
        return user_db.get(name, f"没有找到 {name} 的信息")

    tools = [get_user_info]
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    # ── 使用 MemorySaver 实现持久化 ──────────────────────
    # MemorySaver 是 LangGraph 的记忆组件
    # 它在每次调用后保存状态
    memory = MemorySaver()

    agent = create_react_agent(
        model,
        tools,
        checkpointer=memory,  # 关键：传入 checkpointer
    )

    # ── 多轮对话 ──────────────────────────────────────────
    # thread_id 用于标识不同的对话会话
    config = {"configurable": {"thread_id": "test_session_1"}}

    queries = [
        "你好！我是张三",
        "帮我查一下我的信息",
        "我是什么职业？",
    ]

    for q in queries:
        print(f"\n👤: {q}")
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=q)]},
                config=config,
            )
            last_msg = result["messages"][-1]
            print(f"🤖: {last_msg.content[:100]}")
        except Exception as e:
            print(f"⚠️: {e}")

    print(f"\n✅ Agent 记住了之前的对话！")
    print(f"💡 关键: MemorySaver + thread_id 实现了持久记忆")


# ════════════════════════════════════════════════════════════
# 6. 记忆类型对比总结
# ════════════════════════════════════════════════════════════

def demo_memory_comparison():
    """各种记忆类型的对比"""
    print("\n" + "=" * 50)
    print("📌 示例 6: 记忆类型对比总结")
    print("=" * 50)

    print("""
📊 LangChain 记忆类型对比:

┌─────────────────────────┬──────────┬──────────┬──────────┐
│ 类型                     │ Token 消耗 │ 长对话    │ 实现复杂度 │
├─────────────────────────┼──────────┼──────────┼──────────┤
│ 手动消息历史              │ 高       │ ❌       │ ⭐ 最简单 │
│ BufferMemory             │ 高       │ ❌       │ ⭐ 简单  │
│ BufferWindowMemory (k轮) │ 中       │ ❌       │ ⭐ 简单  │
│ SummaryMemory            │ 低       │ ✅       │ ⭐⭐ 中等 │
│ VectorStoreMemory        │ 中       │ ✅       │ ⭐⭐⭐ 复杂│
│ LangGraph checkpointer   │ 自定义    │ ✅       │ ⭐⭐ 中等 │
└─────────────────────────┴──────────┴──────────┴──────────┘

💡 实战建议:

原型阶段 → 手动管理消息历史（最简单）
短期对话 → BufferWindowMemory（k=5 左右）
长对话 → SummaryMemory + VectorStoreMemory
Agent 项目 → LangGraph MemorySaver（推荐）
生产环境 → Redis 或数据库持久化

📌 LangChain 新版 vs 旧版:

旧版: ConversationBufferMemory, ConversationChain
新版: MessagesPlaceholder + 手动列表 / LangGraph Checkpointer

推荐学习新版，旧版 Memory 类已逐渐被取代。
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   04 - 对话记忆 (Conversation Memory)")
    print("🌟" * 20)

    demo_why_memory()
    demo_buffer_memory()
    demo_summary_memory()
    demo_window_memory()
    demo_agent_with_memory()
    demo_memory_comparison()

    print("\n" + "─" * 50)
    print("✅ Memory 模块完成！🎉")
    print("📌 进入最后一章: 05_advanced/ - 进阶特性")
    print("─" * 50)


if __name__ == "__main__":
    run()
