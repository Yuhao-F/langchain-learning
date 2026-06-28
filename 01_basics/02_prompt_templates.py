"""
=============================
02 - 提示词模板 (Prompt Templates)
=============================

📖 本节学习目标：
    1. 为什么需要 PromptTemplate
    2. 字符串模板 vs 聊天模板
    3. 模板变量和部分填充
    4. Few-shot 示例模板

核心思想：将"提示词的固定部分"和"变量部分"分离，
就像 Python 的 f-string 一样，但更强大也更安全。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. PromptTemplate - 基础字符串模板
# ════════════════════════════════════════════════════════════
# PromptTemplate 是最基本的模板形式，类似于 Python 的 f-string
# 但使用 {} 占位符，并且会自动处理变量的转义和格式化

def demo_basic_template():
    """基础 PromptTemplate 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 1: PromptTemplate 基础用法")
    print("=" * 50)

    from langchain_core.prompts import PromptTemplate

    # ── 创建模板 ──────────────────────────────────────────
    # 使用 from_template 是最简单的方式
    # 模板中的 {topic} 和 {style} 是变量占位符
    template = PromptTemplate.from_template(
        "请用{style}的风格，写一段关于{topic}的介绍，字数不超过50字。"
    )

    # ── 填充模板 ──────────────────────────────────────────
    # 方法 1: format() - 直接得到字符串
    prompt_str = template.format(topic="机器学习", style="幽默")
    print(f"\n📝 format() 结果:")
    print(f"  {prompt_str}")

    # 方法 2: invoke() - 得到 PromptValue 对象（LCEL 风格）
    prompt_val = template.invoke({"topic": "Python", "style": "专业"})
    print(f"\n📝 invoke() 结果:")
    print(f"  {prompt_val.to_string()}")
    print(f"  类型: {type(prompt_val).__name__}")

    # ── 传入模型使用 ──────────────────────────────────────
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini")

    # 将模板和模型通过管道 (|) 连接
    # 这是 LangChain Expression Language (LCEL) 的核心语法
    chain = template | llm

    try:
        response = chain.invoke({"topic": "量子计算", "style": "通俗易懂"})
        print(f"\n🤖 链式调用结果:")
        print(f"  {response.content}")

        # batch 批量调用
        responses = chain.batch([
            {"topic": "区块链", "style": "批判"},
            {"topic": "人工智能", "style": "乐观"},
        ])
        print(f"\n📦 批量结果:")
        for r in responses:
            print(f"  • {r.content[:60]}...")

    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 2. ChatPromptTemplate - 聊天消息模板
# ════════════════════════════════════════════════════════════
# 在实际应用中，我们通常需要构建多角色的对话。
# ChatPromptTemplate 可以为 System、Human、AI 分别设置模板。

def demo_chat_template():
    """ChatPromptTemplate 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 2: ChatPromptTemplate 多角色模板")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import SystemMessage, HumanMessage

    # ── 方式 1: 使用字符串元组列表 ────────────────────────
    # 每个元组 = (角色, 内容模板)
    # 角色可以是: "system", "human", "ai", "placeholder"
    template = ChatPromptTemplate.from_messages([
        ("system", "你是{topic}领域的专家，用{level}的语言回答用户问题。"),
        ("human", "请解释一下{concept}。"),
    ])

    # 查看生成的消息
    messages = template.format_messages(
        topic="机器学习",
        level="初中生能听懂",
        concept="过拟合",
    )
    print(f"\n📝 生成的消息列表:")
    for msg in messages:
        print(f"  [{type(msg).__name__}] {msg.content[:60]}...")

    # ── 方式 2: 使用 Message 对象 ─────────────────────────
    # 更灵活，可以精细控制每个消息的属性
    template2 = ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个翻译助手，把{source_lang}翻译成{target_lang}。"),
        HumanMessage(content="{text}"),
    ])

    prompt = template2.invoke({
        "source_lang": "英文",
        "target_lang": "中文",
        "text": "LangChain is a framework for developing LLM applications.",
    })

    print(f"\n📝 翻译模板:")
    for msg in prompt.to_messages():
        print(f"  [{type(msg).__name__}] {msg.content}")

    # ── 链式调用 ──────────────────────────────────────────
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini")
    chain = template2 | llm

    try:
        response = chain.invoke({
            "source_lang": "中文",
            "target_lang": "英文",
            "text": "人工智能正在改变世界。",
        })
        print(f"\n🤖 翻译结果: {response.content}")
    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 3. 模板变量高级用法
# ════════════════════════════════════════════════════════════

def demo_template_advanced():
    """模板变量高级用法"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 模板变量高级用法")
    print("=" * 50)

    from langchain_core.prompts import PromptTemplate

    # ── 部分变量 (Partial) ────────────────────────────────
    # 场景：你的 prompt 有个固定部分（比如"请用中文回答"）
    # 但不想每次调用都传这个参数

    # 方式 A: 创建时部分填充
    template = PromptTemplate.from_template(
        "请用{language}回答：{question}"
    )
    partial_template = template.partial(language="中文")
    print(f"\n📝 部分变量模板:")
    print(f"  模板变量: {partial_template.input_variables}")
    print(f"  填充结果: {partial_template.format(question='什么是递归？')}")

    # 方式 B: 使用函数动态填充
    # 这在需要动态生成内容（如当前时间）时非常有用
    from datetime import datetime

    def get_date():
        return datetime.now().strftime("%Y年%m月%d日")

    template2 = PromptTemplate.from_template(
        "当前日期: {date}\n用户问题: {question}"
    )
    partial_template2 = template2.partial(date=get_date)
    print(f"\n📝 动态部分变量:")
    print(f"  {partial_template2.format(question='今天有什么新闻？')}")


# ════════════════════════════════════════════════════════════
# 4. Few-shot 示例模板
# ════════════════════════════════════════════════════════════
# Few-shot (少样本学习) 通过在 prompt 中提供几个示例，
# 让模型学会你想要的任务格式和风格。

def demo_fewshot():
    """Few-shot 示例模板"""
    print("\n" + "=" * 50)
    print("📌 示例 4: Few-shot 学习模板")
    print("=" * 50)

    from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

    # ── 准备的示例 ────────────────────────────────────────
    # 每个示例是一个字典，键对应模板中的变量名
    examples = [
        {"input": "开心", "sentiment": "正面"},
        {"input": "愤怒", "sentiment": "负面"},
        {"input": "还行吧", "sentiment": "中性"},
        {"input": "太棒了", "sentiment": "正面"},
    ]

    # ── 示例格式化模板 ───────────────────────────────────
    example_template = PromptTemplate.from_template(
        "输入: {input}\n情感分类: {sentiment}"
    )

    # ── FewShotPromptTemplate ─────────────────────────────
    prompt = FewShotPromptTemplate(
        examples=examples,                  # 示例列表
        example_prompt=example_template,     # 示例的格式
        prefix="请对以下输入进行情感分类：",   # 前缀说明
        suffix="输入: {input}\n情感分类:",    # 后缀（包含用户输入）
        input_variables=["input"],           # 输入变量
        example_separator="\n\n",            # 示例之间的分隔符
    )

    # 测试
    test_input = "这个产品真是太难用了"
    formatted_prompt = prompt.format(input=test_input)
    print(f"\n📝 生成的完整 Prompt:")
    print(formatted_prompt)

    # ── 使用模型 ──────────────────────────────────────────
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini")

    try:
        response = llm.invoke(formatted_prompt)
        print(f"\n🤖 分类结果: {response.content}")
    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")

    # ── Few-shot 进阶：自动选择示例 ───────────────────────
    # 当示例很多时，可以根据输入相似度自动选择最相关的示例
    # （在 RAG 部分会详细讲解）

    # 如果你想用更长久的示例选择方式，可以使用 ExampleSelector
    from langchain_core.example_selectors import SemanticSimilarityExampleSelector

    # 注意：SemanticSimilarityExampleSelector 需要 embeddings
    # 我们会在 RAG 部分深入讲解，这里只是提一下


# ════════════════════════════════════════════════════════════
# 5. MessagePlaceholder - 动态插入消息
# ════════════════════════════════════════════════════════════
# MessagePlaceholder 允许你在模板中预留位置，
# 运行时动态插入一整个消息列表（比如历史对话记录）。

def demo_placeholder():
    """MessagePlaceholder 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 5: MessagePlaceholder（消息占位符）")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import HumanMessage, AIMessage

    # ── 使用 MessagesPlaceholder ──────────────────────────
    # {history} 位置会在运行时被消息列表替换
    template = ChatPromptTemplate.from_messages([
        ("system", "你是一个友好的助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    # ── 传入空历史和新消息 ────────────────────────────────
    prompt = template.invoke({
        "history": [],  # 空历史，表示是新对话
        "input": "你好！",
    })

    print(f"\n📝 带占位符的 prompt:")
    for msg in prompt.to_messages():
        print(f"  [{type(msg).__name__}] {msg.content[:80]}")

    # ── 传入有历史的对话 ─────────────────────────────────
    prompt2 = template.invoke({
        "history": [
            HumanMessage(content="我的名字是张三"),
            AIMessage(content="你好张三！很高兴认识你！"),
        ],
        "input": "我叫什么名字？",
    })

    print(f"\n📝 带历史的 prompt:")
    for msg in prompt2.to_messages():
        print(f"  [{type(msg).__name__}] {msg.content[:80]}")

    # ── 链式调用测试 ──────────────────────────────────────
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini")
    chain = template | llm

    try:
        response = chain.invoke({
            "history": [
                HumanMessage(content="我叫小红"),
                AIMessage(content="你好小红！"),
            ],
            "input": "我叫什么名字？",
        })
        print(f"\n🤖 AI: {response.content}")
    except Exception as e:
        print(f"\n⚠️  调用失败: {e}")


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   02 - 提示词模板 (Prompt Templates)")
    print("🌟" * 20)

    demo_basic_template()
    demo_chat_template()
    demo_template_advanced()
    demo_fewshot()
    demo_placeholder()

    print("\n" + "─" * 50)
    print("✅ 模块 02_prompt_templates 执行完毕")
    print("📌 下一节: 03_chains.py - 链式调用")
    print("─" * 50)


if __name__ == "__main__":
    run()
