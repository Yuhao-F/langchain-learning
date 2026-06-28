"""
=============================
01 - 流式输出 (Streaming)
=============================

📖 本节学习目标：
    1. 什么是流式输出
    2. 在 LangChain 中实现 streaming
    3. 自定义流式处理
    4. 流式输出在链中的应用

流式输出让 LLM 可以逐字（逐 token）地输出内容，
用户不需要等待完整响应，极大地提升了交互体验。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 基础流式输出
# ════════════════════════════════════════════════════════════

def demo_basic_streaming():
    """基础流式输出"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 基础的流式输出")
    print("=" * 50)

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        streaming=True,  # 开启流式输出
    )

    print("\n🤖 流式输出效果（每个 token 逐个出现）:")
    print("-" * 40)

    try:
        # stream() 返回一个迭代器，逐个产生 token
        for chunk in model.stream("用 50 字介绍流式输出的好处"):
            print(chunk.content, end="", flush=True)

        print("\n" + "-" * 40)
        print("✅ 流式输出完成！")

    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 2. 链的流式输出
# ════════════════════════════════════════════════════════════

def demo_chain_streaming():
    """链的流式输出"""
    print("\n" + "=" * 50)
    print("📌 示例 2: 链的流式输出")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    prompt = ChatPromptTemplate.from_template(
        "用{style}的风格写一篇关于{topic}的短文，不超过100字。"
    )
    model = ChatOpenAI(model="gpt-4o-mini", streaming=True)
    parser = StrOutputParser()

    # 链的流式输出
    chain = prompt | model | parser

    print("\n📝 链式流式输出:")
    print("-" * 40)

    try:
        for chunk in chain.stream({"topic": "人工智能", "style": "诗歌"}):
            print(chunk, end="", flush=True)
        print("\n" + "-" * 40)
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 3. 自定义流式处理
# ════════════════════════════════════════════════════════════

def demo_custom_stream_handler():
    """自定义流式处理"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 自定义流式处理")
    print("=" * 50)

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate

    # ── 自定义回调处理器 ──────────────────────────────────
    # 可以定义在流式输出时的自定义行为
    class StreamPrinter(BaseCallbackHandler):
        """自定义流式输出处理器"""

        def __init__(self):
            self.token_count = 0
            self.start_time = None

        def on_llm_start(self, serialized, prompts, **kwargs):
            """LLM 开始调用时触发"""
            import time
            self.start_time = time.time()
            self.token_count = 0
            print("🚀 开始生成...\n")

        def on_llm_new_token(self, token: str, **kwargs):
            """每个新 token 生成时触发"""
            self.token_count += 1
            print(token, end="", flush=True)

        def on_llm_end(self, response, **kwargs):
            """LLM 调用结束时触发"""
            import time
            elapsed = time.time() - self.start_time
            print(f"\n\n📊 统计:")
            print(f"  • 总 token 数: {self.token_count}")
            print(f"  • 总耗时: {elapsed:.2f} 秒")
            print(f"  • 速度: {self.token_count/elapsed:.1f} tokens/秒")

    # ── 使用自定义处理器 ──────────────────────────────────
    handler = StreamPrinter()
    model = ChatOpenAI(
        model="gpt-4o-mini",
        streaming=True,
        callbacks=[handler],  # 传入自定义处理器
    )

    try:
        model.invoke("用 30 字介绍 Python 语言")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 4. 异步流式输出
# ════════════════════════════════════════════════════════════

def demo_async_streaming():
    """异步流式输出"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 异步流式输出")
    print("=" * 50)

    print("""
🔄 异步流式输出 (Async Streaming):

在 Web 应用（FastAPI、Flask）中，异步流式输出非常重要。
它可以让服务器在处理请求的同时，持续向客户端推送数据。

使用 astream() 方法:
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini", streaming=True)

    async for chunk in model.astream("你好"):
        print(chunk.content, end="")

在 FastAPI 中的典型用法:
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    app = FastAPI()

    @app.post("/chat")
    async def chat(query: str):
        async def generate():
            async for chunk in model.astream(query):
                yield chunk.content

        return StreamingResponse(generate(), media_type="text/plain")
    """)


# ════════════════════════════════════════════════════════════
# 5. 事件驱动流式输出 (LangGraph)
# ════════════════════════════════════════════════════════════

def demo_langgraph_streaming():
    """LangGraph 中的流式输出"""
    print("\n" + "=" * 50)
    print("📌 示例 5: Agent 的流式输出")
    print("=" * 50)

    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage
    from langgraph.prebuilt import create_react_agent

    @tool
    def get_info(topic: str) -> str:
        """获取指定主题的信息。"""
        info = {
            "python": "Python 由 Guido van Rossum 创建于 1991 年。",
            "langchain": "LangChain 是一个 LLM 应用框架。",
        }
        return info.get(topic.lower(), f"关于 {topic} 的信息暂不明确")

    tools = [get_info]
    model = ChatOpenAI(model="gpt-4o-mini", streaming=True)
    agent = create_react_agent(model, tools)

    print("\n🤖 Agent 流式输出:")
    print("-" * 40)

    try:
        # 使用 stream() 可以逐事件查看 Agent 执行过程
        for event in agent.stream(
            {"messages": [HumanMessage(content="介绍一下 Python 和 LangChain")]},
            stream_mode="values",  # "values" = 输出完整状态
        ):
            if "messages" in event:
                last_msg = event["messages"][-1]
                if last_msg.content:
                    role = type(last_msg).__name__
                    # 只显示 AI 的回复
                    if role == "AIMessage":
                        print(last_msg.content, end="", flush=True)

        print("\n" + "-" * 40)
        print("✅ Agent 流式输出完成！")

    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   05 Advanced 01 - 流式输出 (Streaming)")
    print("🌟" * 20)

    demo_basic_streaming()
    demo_chain_streaming()
    demo_custom_stream_handler()
    demo_async_streaming()
    demo_langgraph_streaming()

    print("\n" + "─" * 50)
    print("✅ 模块 01_streaming 执行完毕")
    print("📌 下一节: 02_callbacks.py - 回调机制")
    print("─" * 50)


if __name__ == "__main__":
    run()
