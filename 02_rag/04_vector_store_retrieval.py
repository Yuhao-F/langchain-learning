"""
=============================
04 - 向量存储与检索 (Vector Store & Retrieval)
=============================

📖 本节学习目标：
    1. 向量数据库的作用
    2. Chroma 向量库的使用
    3. 构建完整的 RAG 问答系统
    4. 高级检索策略

这是 RAG 的核心部分 —— 把文档变成向量存起来，
然后在需要时快速找到最相关的内容。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 认识向量存储
# ════════════════════════════════════════════════════════════

def demo_vector_store_concept():
    """向量存储的概念"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 向量存储的概念")
    print("=" * 50)

    print("""
📚 向量存储 = 向量数据库

工作流程:
  1. 文档 → 分割 → Embedding → 存入向量库
  2. 用户提问 → Embedding → 搜索相似向量 → 返回匹配文档
  3. 匹配文档 + 问题 → 发给 LLM 生成答案

支持的向量数据库:
  • Chroma        - 轻量级，本地运行，适合学习
  • FAISS         - Facebook 的高效相似度搜索
  • Pinecone      - 云原生向量数据库（付费）
  • Weaviate      - 开源向量搜索引擎
  • Qdrant        - Rust 编写的高性能向量数据库
  • Milvus        - 分布式大规模向量数据库

在本教程中，我们用 Chroma，因为它无需额外安装和配置。
    """)


# ════════════════════════════════════════════════════════════
# 2. 准备示例数据
# ════════════════════════════════════════════════════════════

def prepare_sample_knowledge():
    """创建一个示例知识库"""
    sample_dir = os.path.join(os.path.dirname(__file__), "sample_data")
    os.makedirs(sample_dir, exist_ok=True)
    filepath = os.path.join(sample_dir, "knowledge_base.txt")

    content = """
LangChain 简介
LangChain 是一个用于开发 LLM 应用的框架，由 Harrison Chase 创建。
它提供了模块化的组件和工具，让开发者可以灵活地构建 AI 应用。

核心概念
LangChain 的核心理念包括组件化和可组合性。
开发者可以通过 LCEL（LangChain Expression Language）将各种组件串联起来。

模型 I/O
LangChain 提供了统一的接口来调用各种 LLM。
支持 OpenAI、Anthropic Claude、Google Gemini 等主流模型。
通过 ChatModel 和 LLM 两种接口来与模型交互。

提示词模板
Prompt Template 是 LangChain 中的重要组件。
它帮助开发者将提示词的固定部分和变量部分分离。
支持字符串模板和聊天模板两种形式。

链式调用
Chain 是 LangChain 的核心设计模式。
通过 LCEL 管道符 | 可以将多个组件串联成处理管道。
支持顺序链、并行链、条件分支等。

检索增强生成（RAG）
RAG 让 LLM 可以访问外部知识库。
过程：文档加载 → 文本分割 → 向量化 → 相似度检索 → 生成回答。
这是解决 LLM 知识更新问题的有效方案。

智能体（Agent）
Agent 让 LLM 可以自主决策和调用工具。
通过 ReAct 循环，模型可以思考、行动、观察结果。
支持自定义工具和多种 Agent 类型。

对话记忆
Memory 组件让 LLM 保持对话的上下文。
支持多种记忆类型：缓冲记忆、摘要记忆、向量存储记忆等。

流式输出
Streaming 让 LLM 可以逐 token 输出内容。
提供更好的用户体验，让用户不必等待完整响应。
"""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return filepath


# ════════════════════════════════════════════════════════════
# 3. 使用 Chroma 向量库
# ════════════════════════════════════════════════════════════

def demo_chroma_basic():
    """Chroma 向量库基础操作"""
    print("\n" + "=" * 50)
    print("📌 示例 2: Chroma 向量库基础操作")
    print("=" * 50)

    # ── 准备数据 ──────────────────────────────────────────
    filepath = prepare_sample_knowledge()

    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma

    # 1. 加载文档
    loader = TextLoader(filepath, encoding="utf-8")
    documents = loader.load()
    print(f"📄 加载文档: {len(documents)} 个")

    # 2. 分割文档
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️  分割为: {len(chunks)} 个块")

    # 3. 创建 Embedding 模型
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 4. 创建向量库（会自动生成 Embedding）
    # Chroma 的 persist_directory 参数会保存到本地磁盘
    persist_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
        )
        print(f"💾 向量库已保存到: {persist_dir}")

        # ── 简单检索 ──────────────────────────────────────
        # similarity_search: 按相似度返回最匹配的文档
        query = "什么是 RAG？"
        results = vector_store.similarity_search(query, k=2)

        print(f"\n🔍 搜索: '{query}'")
        print(f"找到 {len(results)} 个相关文档:")
        for i, doc in enumerate(results):
            print(f"\n  [{i+1}] 相似度匹配结果:")
            print(f"      {doc.page_content.strip()[:100]}...")
            print(f"      来源: {doc.metadata}")

        # ── 带分数的检索 ──────────────────────────────────
        # similarity_search_with_relevance_scores: 返回相似度分数
        results_with_score = vector_store.similarity_search_with_relevance_scores(
            query, k=3
        )
        print(f"\n📊 带分数的检索结果:")
        for i, (doc, score) in enumerate(results_with_score):
            print(f"  [{i+1}] 分数: {score:.4f} | 内容: {doc.page_content.strip()[:60]}...")

        # ── 作为检索器使用 ────────────────────────────────
        retriever = vector_store.as_retriever(
            search_type="similarity",  # 或 "mmr" (最大边际相关性)
            search_kwargs={"k": 3},
        )
        retrieved_docs = retriever.invoke(query)
        print(f"\n🔄 作为检索器调用: 找到 {len(retrieved_docs)} 个文档")

        return vector_store

    except Exception as e:
        print(f"\n⚠️  操作失败: {e}")
        return None


# ════════════════════════════════════════════════════════════
# 4. 完整的 RAG 问答系统
# ════════════════════════════════════════════════════════════
# 这是本模块的核心 —— 将前面所有知识整合起来。

def demo_rag_qa():
    """完整的 RAG 问答系统"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 完整的 RAG 问答系统")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_chroma import Chroma

    # ── 构建或加载向量库 ──────────────────────────────────
    persist_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

    if not os.path.exists(persist_dir):
        print("⚠️  向量库不存在，请先运行上一个示例。")
        print("   尝试自动创建...")
        demo_chroma_basic()

    try:
        # ── 加载向量库 ──────────────────────────────────
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        # ── 构建 RAG 链 ──────────────────────────────────
        # 经典的 RAG prompt：让 AI 基于检索到的内容回答问题
        template = """你是一个知识助手。请基于以下提供的上下文回答用户问题。

上下文：
{context}

问题：{question}

请用中文回答。如果你从上下文中找不到答案，请如实说"我找不到相关信息"。
"""
        prompt = ChatPromptTemplate.from_template(template)
        model = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        parser = StrOutputParser()

        # ── LCEL 实现 RAG ────────────────────────────────
        # format_docs 把检索到的文档拼接成字符串
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # 完整的 RAG 链：
        # 1. 从用户问题检索相关文档
        # 2. 把文档格式化为上下文
        # 3. 填充 prompt
        # 4. 调用 LLM
        # 5. 解析输出
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | model
            | parser
        )

        # ── 测试问答 ──────────────────────────────────────
        questions = [
            "什么是 RAG？",
            "LangChain 支持哪些模型？",
            "什么是 LCEL？",
            "LangChain 由谁创建？",
        ]

        for q in questions:
            print(f"\n❓ 问题: {q}")
            print("-" * 40)
            try:
                # 打印检索到的文档（可视化 RAG 过程）
                docs = retriever.invoke(q)
                print(f"📚 检索到 {len(docs)} 个相关文档块:")
                for i, d in enumerate(docs):
                    print(f"   [{i+1}] {d.page_content.strip()[:60]}...")

                answer = rag_chain.invoke(q)
                print(f"🤖 回答: {answer}")
            except Exception as e:
                print(f"⚠️  出错: {e}")

    except Exception as e:
        print(f"\n⚠️  操作失败: {e}")


# ════════════════════════════════════════════════════════════
# 5. 高级检索策略
# ════════════════════════════════════════════════════════════

def demo_advanced_retrieval():
    """高级检索策略"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 高级检索策略")
    print("=" * 50)

    print("""
🚀 除了基本的相似度搜索，LangChain 还支持多种高级检索策略：

1️⃣ MMR (最大边际相关性)
   原理：在相关性和多样性之间取得平衡
   效果：避免返回内容过于相似的多个结果
   retriever = vector_store.as_retriever(
       search_type="mmr",
       search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
   )

2️⃣ Self-Query Retriever（自查询检索）
   原理：让 LLM 从问题中提取过滤条件
   效果：支持根据元数据过滤（如"2024年的文档"）
   from langchain.retrievers.self_query import SelfQueryRetriever

3️⃣ Contextual Compression（上下文压缩）
   原理：检索后再用 LLM 压缩或提取关键信息
   效果：减少传递给 LLM 的 token 数
   from langchain.retrievers import ContextualCompressionRetriever

4️⃣ Ensemble Retriever（集成检索）
   原理：结合多种检索策略的结果
   效果：提高召回率，适合重要场景
   from langchain.retrievers import EnsembleRetriever

5️⃣ MultiQuery Retriever（多查询检索）
   原理：从不同角度生成多个查询
   效果：更全面地覆盖可能的答案
   from langchain.retrievers.multi_query import MultiQueryRetriever

实战建议：
  • 80% 的场景 → 基础相似度搜索就够了
  • 需要多样性 → 用 MMR
  • 追求准确率 → 用 Ensemble + MMR
  • 处理复杂查询 → 用 Self-Query
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   RAG 04 - 向量存储与检索")
    print("🌟" * 20)

    demo_vector_store_concept()
    vs = demo_chroma_basic()
    if vs:
        demo_rag_qa()
    demo_advanced_retrieval()

    print("\n" + "─" * 50)
    print("✅ RAG 模块全部完成！🎉")
    print("📌 进入下一章: 03_agents/ - AI 智能体")
    print("─" * 50)


if __name__ == "__main__":
    run()
