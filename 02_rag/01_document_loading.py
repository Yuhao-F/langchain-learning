"""
=============================
01 - 文档加载 (Document Loading)
=============================

📖 本节学习目标：
    1. LangChain 如何加载各种格式的文档
    2. 理解 Document 对象的结构
    3. 常用的文档加载器

RAG 的第一步是获取文档数据。LangChain 提供了 100+ 种
文档加载器，支持 PDF、网页、数据库、云存储等。

文章开头我们先创建一个示例文件用于演示。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 准备：创建示例文档
# ════════════════════════════════════════════════════════════

def prepare_sample_files():
    """创建示例文档用于后续演示"""
    sample_dir = os.path.join(os.path.dirname(__file__), "sample_data")
    os.makedirs(sample_dir, exist_ok=True)

    # 创建 TXT 文件
    txt_path = os.path.join(sample_dir, "hello.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("""LangChain 是一个用于开发 LLM 应用的框架。
它提供了模块化的组件，让开发者可以灵活地构建 AI 应用。
LangChain 支持多种大语言模型，包括 OpenAI、Claude 等。
它最重要的特性包括：链式调用、智能体、RAG 和记忆功能。""")

    # 创建 Markdown 文件
    md_path = os.path.join(sample_dir, "guide.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("""# LangChain 学习指南

## 基础概念
LangChain 是一个强大的 LLM 应用开发框架。

## 核心模块
1. **模型 I/O** - 与 LLM 的交互接口
2. **检索** - 文档加载、向量存储
3. **链** - 组合多个组件的管道
4. **智能体** - 自主决策和执行

## 实践建议
建议按照 基础 → RAG → 智能体 的顺序学习。
""")
    return sample_dir


# ════════════════════════════════════════════════════════════
# 1. Document 对象结构
# ════════════════════════════════════════════════════════════
# Document 是 LangChain 中表示"文档"的核心数据结构。
# 它只有两个字段：
#   page_content: 文档的文本内容
#   metadata:    文档的元数据（来源、页码、时间等）

def demo_document_object():
    """认识 Document 对象"""
    print("\n" + "=" * 50)
    print("📌 示例 1: Document 对象基础")
    print("=" * 50)

    from langchain_core.documents import Document

    # ── 创建 Document ──────────────────────────────────────
    doc = Document(
        page_content="LangChain 是一个 LLM 应用开发框架。",
        metadata={"source": "教材", "chapter": 1, "author": "LangChain"},
    )

    print(f"\n📄 Document 对象:")
    print(f"  内容: {doc.page_content}")
    print(f"  元数据: {doc.metadata}")
    print(f"  类型: {type(doc).__name__}")

    # Document 是可序列化的
    print(f"\n  JSON 表示: {doc.model_dump()}")

    # ── 多个 Document ─────────────────────────────────────
    docs = [
        Document(page_content="Python 是一种编程语言。", metadata={"topic": "编程"}),
        Document(page_content="机器学习是 AI 的一个分支。", metadata={"topic": "AI"}),
    ]
    print(f"\n📚 文档列表长度: {len(docs)}")


# ════════════════════════════════════════════════════════════
# 2. TextLoader - 纯文本加载
# ════════════════════════════════════════════════════════════

def demo_text_loader():
    """TextLoader 加载文本文件"""
    print("\n" + "=" * 50)
    print("📌 示例 2: TextLoader 加载文本")
    print("=" * 50)

    from langchain_community.document_loaders import TextLoader

    sample_dir = prepare_sample_files()
    txt_path = os.path.join(sample_dir, "hello.txt")

    # ── 基本使用 ──────────────────────────────────────────
    loader = TextLoader(txt_path, encoding="utf-8")
    documents = loader.load()

    print(f"\n📄 加载了 {len(documents)} 个文档:")
    for doc in documents:
        print(f"  内容: {doc.page_content[:80]}...")
        print(f"  元数据: {doc.metadata}")

    # TextLoader 默认将整个文件作为一个 Document
    # 如果需要按行分割，需要配合后续的文本分割器


# ════════════════════════════════════════════════════════════
# 3. DirectoryLoader - 批量加载目录
# ════════════════════════════════════════════════════════════

def demo_directory_loader():
    """DirectoryLoader 批量加载目录中的文件"""
    print("\n" + "=" * 50)
    print("📌 示例 3: DirectoryLoader 批量加载")
    print("=" * 50)

    from langchain_community.document_loaders import DirectoryLoader, TextLoader

    sample_dir = prepare_sample_files()

    # ── 加载目录下所有 .txt 文件 ──────────────────────────
    loader = DirectoryLoader(
        sample_dir,
        glob="**/*.txt",       # 文件匹配模式
        loader_cls=TextLoader,  # 使用 TextLoader 加载每个文件
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,     # 显示进度条
    )

    documents = loader.load()
    print(f"\n📚 加载了 {len(documents)} 个文档:")
    for doc in documents:
        print(f"  📄 {doc.metadata.get('source', 'unknown')}:")
        print(f"     {doc.page_content[:60].strip()}...")


# ════════════════════════════════════════════════════════════
# 4. PyPDFLoader - 加载 PDF 文件
# ════════════════════════════════════════════════════════════

def demo_pdf_loader():
    """PyPDFLoader 加载 PDF (演示代码结构)"""
    print("\n" + "=" * 50)
    print("📌 示例 4: PyPDFLoader 加载 PDF")
    print("=" * 50)

    print("""
使用方式:
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader("path/to/document.pdf")
    pages = loader.load()  # 每页一个 Document

    for page in pages:
        print(f"第 {page.metadata['page']} 页")
        print(page.page_content[:100])

常用 PDF 加载器:
    - PyPDFLoader:   最常用，基于 PyPDF2
    - PyMuPDFLoader: 更快，保留更多格式
    - PDFPlumberLoader: 更好地提取表格
    """)

    # 如果你想测试，可以在这里下载一个示例 PDF
    # 或者使用在线文档 URL:
    # from langchain_community.document_loaders import OnlinePDFLoader


# ════════════════════════════════════════════════════════════
# 5. WebBaseLoader - 加载网页
# ════════════════════════════════════════════════════════════

def demo_web_loader():
    """WebBaseLoader 加载网页内容"""
    print("\n" + "=" * 50)
    print("📌 示例 5: WebBaseLoader 加载网页")
    print("=" * 50)

    from langchain_community.document_loaders import WebBaseLoader

    # ── 加载网页 ──────────────────────────────────────────
    # 注意：需要安装 httpx 和 beautifulsoup4
    urls = [
        "https://python.langchain.com/docs/introduction/",
        # 可以添加更多 URL
    ]

    print(f"\n🌐 尝试加载网页（需要网络）:")
    for url in urls:
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            print(f"\n  加载: {url}")
            print(f"  长度: {len(docs)} 个 Document")
            print(f"  预览: {docs[0].page_content[:100]}...")
            break  # 只试第一个
        except Exception as e:
            print(f"  ⚠️  加载失败: {e}")
            print(f"  可能原因：网络问题或缺少依赖")
            print(f"  安装依赖: pip install httpx beautifulsoup4")


# ════════════════════════════════════════════════════════════
# 6. 其他常用加载器（概览）
# ════════════════════════════════════════════════════════════

def demo_more_loaders():
    """更多文档加载器概览"""
    print("\n" + "=" * 50)
    print("📌 示例 6: 更多加载器一览")
    print("=" * 50)

    print("""
📋 LangChain 常用文档加载器:

┌──────────────┬────────────────────┬─────────────────────┐
│ 加载器        │ 适用场景            │ 安装方式             │
├──────────────┼────────────────────┼─────────────────────┤
│ TextLoader   │ .txt 文件           │ 内置                │
│ PyPDFLoader  │ PDF 文件            │ pip install pypdf   │
│ CSVLoader    │ CSV/Excel 文件      │ 内置                │
│ JSONLoader   │ JSON 文件           │ 内置                │
│ WebBaseLoader│ 网页抓取            │ pip install bs4     │
│ SeleniumLoader│ JavaScript 渲染页  │ pip install selenium│
│ GitLoader    │ Git 仓库            │ pip install GitPython│
│ YoutubeLoader│ YouTube 字幕        │ pip install yt_dlp  │
│ NotionDBLoader│ Notion 数据库      │ pip install notion  │
└──────────────┴────────────────────┴─────────────────────┘

选择加载器的原则:
    1. 先看 LangChain 文档有没有现成的加载器
    2. 没有的话用通用加载器 + 自定义解析
    3. 特殊格式可以自己写加载器（继承 BaseLoader）
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   RAG 01 - 文档加载 (Document Loading)")
    print("🌟" * 20)

    demo_document_object()
    demo_text_loader()
    demo_directory_loader()
    demo_pdf_loader()
    demo_web_loader()
    demo_more_loaders()

    print("\n" + "─" * 50)
    print("✅ 模块 01_document_loading 执行完毕")
    print("📌 下一节: 02_text_splitting.py - 文本分割")
    print("─" * 50)


if __name__ == "__main__":
    run()
