"""
=============================
02 - 文本分割 (Text Splitting)
=============================

📖 本节学习目标：
    1. 为什么需要文本分割
    2. TextSplitter 的工作原理
    3. 不同分割策略的对比
    4. 如何选择合适的分割参数

核心问题：LLM 有上下文窗口限制（如 8k/128k tokens），
你不能把整本书一次性塞给模型。文本分割解决了这个问题。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 为什么需要文本分割
# ════════════════════════════════════════════════════════════

def demo_why_split():
    """为什么要分割文本"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 为什么需要文本分割？")
    print("=" * 50)

    print("""
🔍 场景：你想让 AI 分析一本 300 页的 PDF

问题 1: Token 限制
  - GPT-4o-mini 上下文窗口 = 128K tokens
  - 一页书 ≈ 500 tokens
  - 300 页 = 150K tokens > 128K ❌

问题 2: 检索精度
  - 不分割：你把整本书给 AI → 它找不到具体细节
  - 分割后：只检索相关的段落 → 精准回答
  - 就像用搜索引擎搜索，而不是读整本书

问题 3: 计算成本
  - 嵌入完整的书 = 价格高、速度慢
  - 分割后只嵌入相关段落 = 省时省钱

✅ 解决方案：把大文档切成合理大小的小块（Chunks）
    """)


# ════════════════════════════════════════════════════════════
# 2. RecursiveCharacterTextSplitter（最常用）
# ════════════════════════════════════════════════════════════
# 这是 LangChain 推荐的分割器，也是默认选项。
# 它递归地尝试不同的分隔符来分割文本：
#   "\n\n" → "\n" → "。" → "!" → "?" → "，" → " " → ""
# 这样可以最大程度保持语义完整性。

def demo_recursive_splitter():
    """RecursiveCharacterTextSplitter 演示"""
    print("\n" + "=" * 50)
    print("📌 示例 2: RecursiveCharacterTextSplitter")
    print("=" * 50)

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # ── 准备长文本 ──────────────────────────────────────
    long_text = """
LangChain 框架介绍

第一章：基础概念

LangChain 是一个强大的 LLM 应用开发框架。它提供了丰富的工具和组件，
帮助开发者快速构建基于大语言模型的应用程序。

1.1 什么是 LangChain
LangChain 由 Harrison Chase 创建，是一个开源项目。
它的核心理念是"数据感知"和"代理性"。
数据感知意味着 LLM 可以连接到外部数据源。
代理性意味着 LLM 可以与环境进行交互。

1.2 核心特性
LangChain 提供了模块化的设计，包括：
- 模型 I/O：与 LLM 交互的标准化接口
- 检索：文档加载、转换、存储和查询
- 链：组合多个组件的管道
- 智能体：让 LLM 自主决策和行动

第二章：实践指南

2.1 安装配置
使用 pip 安装 LangChain：
pip install langchain langchain-openai

2.2 快速开始
首先导入必要的模块，然后配置模型。
创建提示词模板，构建处理链。
最后调用链来处理输入。

2.3 进阶用法
学习 LCEL 表达式语言。
掌握智能体开发技巧。
理解 RAG 的实现原理。
"""

    # ── 关键参数 ──────────────────────────────────────────
    # chunk_size:    每个块的目标大小（按字符或 token 计算）
    # chunk_overlap: 块之间的重叠字符数（保持上下文连贯）
    # separators:    分隔符优先级列表
    #
    # chunk_overlap 为什么重要？
    #   如果一段话恰好被切在中间，下个块没有前半部分
    #   加上重叠可以确保关键信息不会被切断

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,         # 每块约 100 个字符
        chunk_overlap=20,       # 每块重叠 20 个字符
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
        length_function=len,    # 计算长度的函数
    )

    chunks = splitter.split_text(long_text)
    print(f"\n📚 分割后: {len(chunks)} 个块\n")

    for i, chunk in enumerate(chunks):
        print(f"  ┌─ 块 {i+1} (长度: {len(chunk)} 字符) ─────────")
        print(f"  │ {chunk.strip()}")
        print(f"  └{'─'*40}")
        print()

    # ── 分割成 Document 对象 ──────────────────────────────
    # 如果你有 Document 对象，使用 split_documents()
    from langchain_core.documents import Document

    doc = Document(page_content=long_text, metadata={"source": "教程"})
    doc_chunks = splitter.split_documents([doc])

    print(f"📦 split_documents 结果:")
    print(f"  输入: 1 个 Document")
    print(f"  输出: {len(doc_chunks)} 个 Document (每个保留元数据)")
    print(f"  第 1 块元数据: {doc_chunks[0].metadata}")


# ════════════════════════════════════════════════════════════
# 3. 不同分割策略对比
# ════════════════════════════════════════════════════════════

def demo_splitter_comparison():
    """不同分割器的对比"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 分割策略对比")
    print("=" * 50)

    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter,
        CharacterTextSplitter,
        TokenTextSplitter,
    )

    sample_text = "Hello world! " * 50  # 重复 50 次

    print(f"\n原始文本长度: {len(sample_text)} 字符\n")

    # ── 方法 1: CharacterTextSplitter ─────────────────────
    # 最简单的分割，按固定字符数切分
    char_splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=50,
        chunk_overlap=10,
    )
    char_chunks = char_splitter.split_text(sample_text)
    print(f"🔹 CharacterTextSplitter (按字符): {len(char_chunks)} 块")

    # ── 方法 2: RecursiveCharacterTextSplitter ────────────
    # 递归智能分割（推荐）
    rec_splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=10,
        separators=[" ", ""],
    )
    rec_chunks = rec_splitter.split_text(sample_text)
    print(f"🔸 RecursiveCharacterTextSplitter: {len(rec_chunks)} 块")

    # ── 方法 3: TokenTextSplitter ─────────────────────────
    # 按 token 数分割（更精确）
    # 注意：需要安装 tiktoken
    try:
        token_splitter = TokenTextSplitter(
            chunk_size=20,     # 按 token 数，不是字符数
            chunk_overlap=5,
            encoding_name="cl100k_base",  # OpenAI 使用的编码
        )
        token_chunks = token_splitter.split_text(sample_text)
        print(f"🔹 TokenTextSplitter (按 token): {len(token_chunks)} 块")
    except Exception as e:
        print(f"🔹 TokenTextSplitter: 需要安装 tiktoken (pip install tiktoken)")


# ════════════════════════════════════════════════════════════
# 4. 选择参数的经验法则
# ════════════════════════════════════════════════════════════

def demo_parameter_guide():
    """如何选择分割参数"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 参数选择指南")
    print("=" * 50)

    print("""
🎯 chunk_size 选择建议:

┌─────────────┬──────────────┬──────────────────────────┐
│ 任务类型      │ chunk_size   │ 原因                      │
├─────────────┼──────────────┼──────────────────────────┤
│ 语义搜索      │ 200-500      │ 短文匹配度高               │
│ 问答系统      │ 500-1000     │ 需包含完整的上下文          │
│ 文本摘要      │ 1000-2000    │ 需要较长段落才够概括        │
│ 代码分析      │ 300-800      │ 函数或类级别较合适          │
│ 翻译          │ 500-1500     │ 段落级别翻译质量好          │
└─────────────┴──────────────┴──────────────────────────┘

🎯 chunk_overlap 选择建议:
  - 一般是 chunk_size 的 10%-20%
  - 太大会产生大量冗余，浪费 token
  - 太小可能导致上下文断裂

📐 中文分割注意事项:
  - 中文没有空格分词，建议加 "。" "！" "？" 作为分隔符
  - 可以使用 jieba 分词辅助（需要额外安装）
  - 默认的 RecursiveCharacterTextSplitter 对中文支持良好
    """)


# ════════════════════════════════════════════════════════════
# 5. 按代码分割
# ════════════════════════════════════════════════════════════

def demo_code_splitter():
    """按代码结构分割"""
    print("\n" + "=" * 50)
    print("📌 示例 5: 按代码结构分割")
    print("=" * 50)

    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter,
        Language,
    )

    # Python 代码示例
    python_code = """
def hello():
    print("Hello, World!")

class Calculator:
    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b

# 使用示例
calc = Calculator()
result = calc.add(1, 2)
print(result)
"""

    # ── Language.PYTHON 会自动使用 Python 的分隔符 ────────
    # 支持: CPP, GO, JAVA, JS, PHP, PROTO, PYTHON, RST, RUBY, RUST, SCALA, SWIFT, MARKDOWN, LATEX, HTML, SOL
    try:
        python_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=50,
            chunk_overlap=10,
        )

        chunks = python_splitter.split_text(python_code)
        print(f"\n🐍 Python 代码分割: {len(chunks)} 块\n")

        for i, chunk in enumerate(chunks):
            print(f"  块 {i+1}:")
            print(f"  {chunk.strip()}")
            print()

    except Exception as e:
        print(f"\n⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   RAG 02 - 文本分割 (Text Splitting)")
    print("🌟" * 20)

    demo_why_split()
    demo_recursive_splitter()
    demo_splitter_comparison()
    demo_parameter_guide()
    demo_code_splitter()

    print("\n" + "─" * 50)
    print("✅ 模块 02_text_splitting 执行完毕")
    print("📌 下一节: 03_embeddings.py - 嵌入向量")
    print("─" * 50)


if __name__ == "__main__":
    run()
