"""
=============================
01 - LLM 调用基础
=============================

📖 本节学习目标：
    1. 如何配置和调用 LLM（大语言模型）
    2. ChatModel 和 LLM 的区别
    3. 理解 Message（消息）的概念
    4. SystemMessage / HumanMessage / AIMessage

在开始之前，请确保：
    - 在项目根目录创建了 .env 文件
    - 填写了 OPENAI_API_KEY（或其他模型的 API Key）

如果不想付费，也可以使用 Ollama 本地模型（见文末拓展部分）。
"""

# ════════════════════════════════════════════════════════════
# 1. 基础配置：加载环境变量
# ════════════════════════════════════════════════════════════
import os
from dotenv import load_dotenv

load_dotenv()  # 从 .env 文件加载环境变量

# 检查 API Key 是否已配置
if not os.getenv("OPENAI_API_KEY"):
    print("⚠️  未检测到 OPENAI_API_KEY，请先在 .env 文件中配置")
    print("   或者设置环境变量: export OPENAI_API_KEY='your-key-here'")
    print("   以问答模式继续演示...\n")


# ════════════════════════════════════════════════════════════
# 2. 基础 LLM 调用（传统 Completion 模型）
# ════════════════════════════════════════════════════════════
# LangChain 支持两种模型接口：
#   - LLM: 输入字符串，输出字符串（传统方式）
#   - ChatModel: 输入 Message 列表，输出 Message（新版推荐）
#
# 目前 ChatModel 是主流，LLM 接口正在逐步淘汰。

def demo_llm_basic():
    """基础 LLM 调用演示"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 基础的 LLM 调用")
    print("=" * 50)

    from langchain_openai import ChatOpenAI

    # ── 创建模型实例 ──────────────────────────────────────
    # ChatOpenAI 是最常用的聊天模型封装
    #
    # 参数说明：
    #   model: 模型名称（gpt-4o-mini 性价比高，适合学习）
    #   temperature: 温度参数 (0~2)，越低越确定，越高越有创造力
    #   max_tokens: 最大生成 token 数
    #
    # 如果你使用国内模型（如 DeepSeek），只需修改 base_url 和 model：
    #   ChatOpenAI(
    #       model="deepseek-chat",
    #       openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    #       openai_api_base=os.getenv("DEEPSEEK_BASE_URL"),
    #   )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        max_tokens=None,  # 不限制最大长度，由模型自动决定
    )

    try:
        # ── invoke: 最基础的调用方式 ──────────────────────
        # 传入一个字符串，返回一个 AIMessage 对象
        response = llm.invoke("用一句话解释什么是 LangChain")
        print(f"\n💬 用户: 用一句话解释什么是 LangChain")
        print(f"🤖 AI: {response.content}")
        print(f"   (类型: {type(response).__name__})")

        # ── batch: 批量调用 ──────────────────────────────
        # 同时发送多个请求，提高效率
        print(f"\n📦 batch 批量调用:")
        questions = [
            "Python 中 list 和 tuple 的区别是什么？",
            "什么是 Python 装饰器？",
        ]
        responses = llm.batch(questions)
        for q, r in zip(questions, responses):
            print(f"  Q: {q}")
            print(f"  A: {r.content[:80]}...")
            print()

    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")
        print("   可能原因: API Key 无效、网络不通、模型被限流")
        print("   可以继续阅读代码学习，API 逻辑是相同的\n")


# ════════════════════════════════════════════════════════════
# 3. ChatModel 与消息类型
# ════════════════════════════════════════════════════════════
# ChatModel 的核心优势在于它可以区分"不同角色的消息"：
#
#   SystemMessage    系统指令（设定 AI 的行为和角色）
#   HumanMessage     用户消息（你提的问题）
#   AIMessage        AI 的回复（模型生成的回答）
#   ToolMessage      工具调用结果（智能体功能）
#
# 这种区分使得对话管理更加精细，也便于实现复杂的对话逻辑。

def demo_chat_messages():
    """ChatModel 与多种消息类型的演示"""
    print("\n" + "=" * 50)
    print("📌 示例 2: 使用多类型消息")
    print("=" * 50)

    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    # ── 构造对话消息 ──────────────────────────────────────
    # 将整个对话历史传入模型，让它"记得"上下文
    messages = [
        SystemMessage(content="你是一个 Python 导师，用通俗易懂的方式回答问题。"),
        HumanMessage(content="什么是 Python 的列表推导式？"),
        # 通常我们不会手动创建 AIMessage（它是由模型生成的）
        # 但当你需要把历史对话传给模型时，需要包含之前的 AIMessage
    ]

    try:
        response = llm.invoke(messages)
        print(f"\n💬 System: 你是一个 Python 导师...")
        print(f"💬 Human: 什么是 Python 的列表推导式？")
        print(f"🤖 AI: {response.content}")

        # ── 继续对话 ──────────────────────────────────────
        # 追加消息，模拟多轮对话
        messages.append(response)  # 把 AI 的回复加进去
        messages.append(HumanMessage(content="能给我举个实际例子吗？"))

        response2 = llm.invoke(messages)
        print(f"\n💬 Human: 能给我举个实际例子吗？")
        print(f"🤖 AI: {response2.content}")

    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 4. 基本参数调优
# ════════════════════════════════════════════════════════════

def demo_model_params():
    """展示不同参数的效果对比"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 模型参数调优")
    print("=" * 50)

    from langchain_openai import ChatOpenAI

    # ── 低温度：确定性高 ──────────────────────────────────
    llm_deterministic = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,  # 每次输出几乎一样
    )

    # ── 高温度：创造力强 ──────────────────────────────────
    llm_creative = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=1.5,  # 输出更多样化但可能不够准确
    )

    prompt = "给一个宠物猫起 3 个有创意的名字"

    try:
        r1 = llm_deterministic.invoke(prompt)
        r2 = llm_creative.invoke(prompt)

        print(f"\n提示词: {prompt}")
        print(f"\n❄️ temperature=0.0 (确定): {r1.content}")
        print(f"\n🔥 temperature=1.5 (创意): {r2.content}")

    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 5. 模型元信息
# ════════════════════════════════════════════════════════════

def demo_response_metadata():
    """查看模型返回的元信息（Token 用量等）"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 响应元信息")
    print("=" * 50)

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini")

    try:
        response = llm.invoke("Hello, 用中文回复我")

        # response 不仅包含文本内容，还包含丰富的元信息
        print(f"\n内容: {response.content}")
        print(f"\n元信息 (response_metadata):")
        for key, value in response.response_metadata.items():
            print(f"  {key}: {value}")

        # 使用技巧：
        # response_metadata 中的 usage 字段可以帮你跟踪 API 费用
        if "token_usage" in response.response_metadata:
            usage = response.response_metadata["token_usage"]
            print(f"\n💰 Token 用量:")
            print(f"  输入 tokens: {usage.get('prompt_tokens', 'N/A')}")
            print(f"  输出 tokens: {usage.get('completion_tokens', 'N/A')}")
            print(f"  总计 tokens: {usage.get('total_tokens', 'N/A')}")

    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 6. 拓展：使用 Ollama 本地模型（免费）
# ════════════════════════════════════════════════════════════
# 如果你想完全免费学习 LangChain，可以使用 Ollama 运行本地模型：
#
# 1. 安装 Ollama: https://ollama.com
# 2. 下载模型: ollama pull qwen2.5:7b 或 ollama pull llama3.1:8b
# 3. 使用 ChatOllama 调用:
#
#    from langchain_ollama import ChatOllama
#    llm = ChatOllama(model="qwen2.5:7b", temperature=0.7)
#    response = llm.invoke("你好")
#

# ════════════════════════════════════════════════════════════
# 运行所有示例
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   01 - LLM 调用基础")
    print("🌟" * 20)

    demo_llm_basic()
    demo_chat_messages()
    demo_model_params()
    demo_response_metadata()

    print("\n" + "─" * 50)
    print("✅ 模块 01_llm_basics 执行完毕")
    print("📌 下一节: 02_prompt_templates.py - 提示词模板")
    print("─" * 50)


if __name__ == "__main__":
    run()
