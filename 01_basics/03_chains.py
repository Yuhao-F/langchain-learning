"""
=============================
03 - 链式调用 (Chains)
=============================

📖 本节学习目标：
    1. 什么是 LCEL（LangChain Expression Language）
    2. 用 | 管道符将组件串联起来
    3. 分支、合并、条件路由
    4. 自定义链

LCEL 是 LangChain 最重要的设计 —— 它把 LLM 应用变成了
"组件管道"，就像 Unix 的管道 (|) 一样灵活。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 最简单的链：Prompt + Model + OutputParser
# ════════════════════════════════════════════════════════════
# LCEL 的核心语法就是用 | 连接组件：
#   chain = prompt | model | output_parser
# 每次调用 chain.invoke(input)，数据从左到右流过每个组件。

def demo_simple_chain():
    """最简单的链式调用"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 基础链 Prompt → Model → OutputParser")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    # ── 定义组件 ──────────────────────────────────────────
    prompt = ChatPromptTemplate.from_template(
        "用{tone}的语气写一句关于{subject}的话。"
    )
    model = ChatOpenAI(model="gpt-4o-mini")
    # StrOutputParser 把 AIMessage.content 提取为纯字符串
    output_parser = StrOutputParser()

    # ── 组装成链 ──────────────────────────────────────────
    chain = prompt | model | output_parser

    print(f"📋 链的组成: {chain}")

    # ── 调用 ──────────────────────────────────────────────
    try:
        result = chain.invoke({"tone": "幽默", "subject": "编程"})
        print(f"\n✅ 链的输出: {result}")
        print(f"📦 输出类型: {type(result).__name__}")

        # 对比：不使用输出解析器
        raw_chain = prompt | model
        raw_result = raw_chain.invoke({"tone": "幽默", "subject": "编程"})
        print(f"\n📦 无解析器输出类型: {type(raw_result).__name__}")
        print(f"   使用 StrOutputParser 后可直接拿到纯文本!")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 2. RunnablePassthrough - 数据流转
# ════════════════════════════════════════════════════════════
# RunnablePassthrough 是 LCEL 中的"直通"组件：
#   - 不带参数: 原封不动传递输入
#   - 带 assign: 在输入字典中添加新字段
# 用于在链中传递上下文、组合多个路径的数据。

def demo_runnable_passthrough():
    """RunnablePassthrough 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 2: RunnablePassthrough 数据传递")
    print("=" * 50)

    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    # ── 基础用法：透传 ──────────────────────────────────
    print(f"\n--- RunnablePassthrough() ---")
    passthrough = RunnablePassthrough()
    result = passthrough.invoke({"name": "Alice", "age": 25})
    print(f"输入 = 输出: {result}")

    # ── assign: 添加新字段 ──────────────────────────────
    print(f"\n--- RunnablePassthrough.assign() ---")
    chain = RunnablePassthrough.assign(
        greeting=lambda x: f"你好，{x['name']}！"
    )
    result = chain.invoke({"name": "Bob"})
    print(f"增强后的数据: {result}")
    # 输出: {'name': 'Bob', 'greeting': '你好，Bob！'}

    # ── 实际应用：先生成再评价 ──────────────────────────
    print(f"\n--- 实际应用：写作文 + 评价 ---")
    model = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()

    write_prompt = ChatPromptTemplate.from_template(
        "写一篇关于{topic}的短文，不超过50字。"
    )

    review_prompt = ChatPromptTemplate.from_template(
        "评价以下短文：\n{essay}\n优点是什么？缺点是什么？"
    )

    # 完整的链：先写文章 → 保存文章 → 再评价
    write_chain = write_prompt | model | parser

    full_chain = (
        RunnablePassthrough.assign(essay=write_chain)  # 先写文章
        | review_prompt                                # 然后用文章来评价
        | model
        | parser
    )

    try:
        result = full_chain.invoke({"topic": "人工智能"})
        print(f"✅ 最终结果: {result}")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 3. RunnableBranch - 条件分支
# ════════════════════════════════════════════════════════════
# 根据不同条件走不同的处理路径。
# 常用于：问题分类后交给不同的专家模型处理。

def demo_runnable_branch():
    """条件分支链"""
    print("\n" + "=" * 50)
    print("📌 示例 3: RunnableBranch 条件分支")
    print("=" * 50)

    from langchain_core.runnables import RunnableBranch, RunnablePassthrough
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()

    # ── 定义不同领域的回答链 ────────────────────────────
    tech_chain = (
        ChatPromptTemplate.from_template("你是一个技术专家。请回答：{question}")
        | model | parser
    )

    medical_chain = (
        ChatPromptTemplate.from_template("你是一个医疗顾问。请回答：{question}")
        | model | parser
    )

    general_chain = (
        ChatPromptTemplate.from_template("请回答：{question}")
        | model | parser
    )

    # ── 分类器 ──────────────────────────────────────────
    classifier_prompt = ChatPromptTemplate.from_template(
        "将以下问题分类为 'tech', 'medical', 或 'general'，只输出分类词。\n问题: {question}"
    )
    classifier = classifier_prompt | model | parser

    # ── 构建条件链 ──────────────────────────────────────
    # lambda x: x["topic"] == "tech" 是判断条件
    # 如果条件为 True，走对应的链；否则继续判断下一个条件
    branch = RunnableBranch(
        (lambda x: x["topic"] == "tech", tech_chain),
        (lambda x: x["topic"] == "medical", medical_chain),
        general_chain,  # 默认分支
    )

    # ── 第一步：分类 → 第二步：分支回答 ────────────────
    full_chain = (
        RunnablePassthrough.assign(topic=classifier)
        | branch
    )

    try:
        questions = [
            "Python 的 GIL 是什么？",
            "感冒了怎么办？",
            "今天天气怎么样？",
        ]
        for q in questions:
            result = full_chain.invoke({"question": q})
            print(f"\nQ: {q}")
            print(f"A: {result[:80]}...")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 4. RunnableParallel - 并行执行
# ════════════════════════════════════════════════════════════
# 将多个链并行运行，最后合并结果。
# 经典应用：让多个模型从不同角度分析同一个问题。

def demo_runnable_parallel():
    """并行执行链"""
    print("\n" + "=" * 50)
    print("📌 示例 4: RunnableParallel 并行处理")
    print("=" * 50)

    from langchain_core.runnables import RunnableParallel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()

    # ── 多个分析视角 ──────────────────────────────────
    pros_chain = (
        ChatPromptTemplate.from_template(
            "列出{topic}的3个优点，用数字列表。"
        )
        | model | parser
    )

    cons_chain = (
        ChatPromptTemplate.from_template(
            "列出{topic}的3个缺点，用数字列表。"
        )
        | model | parser
    )

    summary_chain = (
        ChatPromptTemplate.from_template(
            "综合以下观点，给出{total}字的总结：\n\n优点：{pros}\n\n缺点：{cons}"
        )
        | model | parser
    )

    # ── 并行执行 pros 和 cons ──────────────────────────
    parallel = RunnableParallel(
        pros=pros_chain,
        cons=cons_chain,
    )

    # ── 完整流程：先并行分析，再综合总结 ─────────────
    full_chain = parallel | summary_chain

    try:
        result = full_chain.invoke({"topic": "远程办公", "total": 50})
        print(f"📊 并行分析完成:")
        print(f"\n✅ 综合总结: {result}")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 5. 自定义 Runnable
# ════════════════════════════════════════════════════════════
# 通过继承 RunnableBinding 或实现 Runnable 接口，
# 你可以创建任意自定义组件。

def demo_custom_runnable():
    """自定义 Runnable"""
    print("\n" + "=" * 50)
    print("📌 示例 5: 自定义 Runnable 组件")
    print("=" * 50)

    from langchain_core.runnables import Runnable
    from typing import Iterator

    # ── 继承 Runnable 实现自定义组件 ────────────────────
    class ReverseRunnable(Runnable):
        """将输入文本反转的自定义组件"""
        def invoke(self, input, config=None, **kwargs):
            # 如果输入是字典，假设有 "text" 字段
            if isinstance(input, dict):
                return {k: v[::-1] if isinstance(v, str) else v
                        for k, v in input.items()}
            return str(input)[::-1]

        def stream(self, input, config=None, **kwargs):
            """支持流式输出"""
            result = self.invoke(input, config)
            for char in str(result):
                yield char

    # ── 测试自定义组件 ────────────────────────────────────
    reverser = ReverseRunnable()

    # 单独使用
    result = reverser.invoke("Hello LangChain!")
    print(f"\n🔀 反转: 'Hello LangChain!' → '{result}'")

    # 在链中使用
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    prompt = ChatPromptTemplate.from_template("用三个词描述{topic}")
    model = ChatOpenAI(model="gpt-4o-mini")

    # prompt → model → 反转
    chain = prompt | model | StrOutputParser() | reverser

    try:
        result = chain.invoke({"topic": "Python"})
        print(f"\n✅ 自定义链结果: {result}")
        print(f"   (提示: 这是反转后的文本)")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 6. 链的调试
# ════════════════════════════════════════════════════════════

def demo_chain_debug():
    """链的调试技巧"""
    print("\n" + "=" * 50)
    print("📌 示例 6: 链的调试技巧")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini")

    # ── 技巧 1: 使用 print 查看中间结果 ──────────────────
    # RunnablePassthrough() 配合 lambda 函数打印数据流
    debug_chain = (
        RunnablePassthrough()  # 在这里可以打日志
        | ChatPromptTemplate.from_template("请问：{question}")
        | model
        | StrOutputParser()
    )

    # 更好的方式是创建一个"日志" Runnable
    from langchain_core.runnables import RunnableLambda

    def log_step(step_name):
        return RunnableLambda(lambda x: (
            print(f"  🔍 [{step_name}]: {str(x)[:50]}...") or x
        ))

    chain_with_log = (
        log_step("输入")
        | ChatPromptTemplate.from_template("请问：{question}")
        | log_step("Prompt 后")
        | model
        | log_step("模型输出")
        | StrOutputParser()
        | log_step("最终结果")
    )

    try:
        result = chain_with_log.invoke({"question": "Python 有哪些优点？"})
        print(f"\n✅ 最终: {result[:50]}...")
    except Exception as e:
        print(f"\n⚠️  出错: {e}")

    # ── 技巧 2: 获取链的图（需要 graphviz） ────────────
    # print(chain.get_graph().print_ascii())
    # 可以打印出链的结构图


# ════════════════════════════════════════════════════════════
# 运行所有示例
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   03 - 链式调用 (Chains)")
    print("🌟" * 20)

    demo_simple_chain()
    demo_runnable_passthrough()
    demo_runnable_branch()
    demo_runnable_parallel()
    demo_custom_runnable()
    demo_chain_debug()

    print("\n" + "─" * 50)
    print("✅ 模块 03_chains 执行完毕")
    print("📌 进入下一章: 02_rag/ - 检索增强生成")
    print("─" * 50)


if __name__ == "__main__":
    run()
