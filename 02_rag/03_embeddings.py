"""
=============================
03 - 嵌入向量 (Embeddings)
=============================

📖 本节学习目标：
    1. 什么是嵌入向量（Embedding）
    2. 如何将文本转换为向量
    3. 语义相似度的计算
    4. 不同 Embedding 模型的对比

嵌入向量是将文本转换为固定长度的数字数组。
语义相近的文本，它们的向量距离也相近 —— 这就是搜索的基础。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 什么是 Embedding
# ════════════════════════════════════════════════════════════

def demo_embedding_concept():
    """理解 Embedding 概念"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 理解 Embedding")
    print("=" * 50)

    print("""
🧠 Embedding 是什么？

简单说：把文字变成"坐标"。

比如：
  "猫"          → [0.2, 0.8, -0.3, ...]  (1536 维向量)
  "狗"          → [0.3, 0.7, -0.2, ...]  (猫和狗向量接近)
  "汽车"        → [-0.5, 0.1, 0.9, ...]  (和猫距离远)
  "可爱的猫咪"  → [0.25, 0.75, -0.25, ...] (和"猫"距离近)

找到"和问题语义最相似的文本块" → 这就是 RAG 的检索核心。
    """)


# ════════════════════════════════════════════════════════════
# 2. OpenAI Embeddings
# ════════════════════════════════════════════════════════════

def demo_openai_embeddings():
    """使用 OpenAI 的 Embedding 模型"""
    print("\n" + "=" * 50)
    print("📌 示例 2: OpenAI Embeddings")
    print("=" * 50)

    from langchain_openai import OpenAIEmbeddings

    # ── 初始化 Embedding 模型 ─────────────────────────────
    # text-embedding-3-small: 性价比高，默认 1536 维
    # text-embedding-3-large: 更精确，最高 3072 维
    # text-embedding-ada-002: 旧版，1536 维
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        # dimensions: 可以指定输出维度（省钱小技巧）
        # 1536 是默认值，设为 256 也能用，但精度略降
        # dimensions=256,
    )

    # ── 嵌入单个文本 ─────────────────────────────────────
    try:
        vector = embeddings.embed_query("LangChain 是一个 LLM 框架")
        print(f"\n📊 单文本嵌入:")
        print(f"  维度: {len(vector)}")
        print(f"  前 5 个值: {vector[:5]}")
        print(f"  后 5 个值: {vector[-5:]}")

        # ── 嵌入多个文本 ───────────────────────────────────
        texts = [
            "LangChain 是一个 LLM 框架",
            "Python 是一种编程语言",
            "今天的天气很好",
        ]
        vectors = embeddings.embed_documents(texts)
        print(f"\n📦 多文本嵌入:")
        for i, (text, vec) in enumerate(zip(texts, vectors)):
            print(f"  [{i}] {text[:20]}... → {len(vec)} 维向量")

        # ── 语义相似度计算 ─────────────────────────────────
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        # 计算相似度矩阵
        sim_matrix = cosine_similarity(vectors)

        print(f"\n🔍 语义相似度矩阵:")
        print(f"  {'':<20} {'[0]':>8} {'[1]':>8} {'[2]':>8}")
        for i in range(3):
            label = f"[{i}] {texts[i][:15]}"
            print(f"  {label:<20} {sim_matrix[i][0]:>8.4f} {sim_matrix[i][1]:>8.4f} {sim_matrix[i][2]:>8.4f}")

        # 结果分析
        print(f"\n💡 分析:")
        print(f"  • '{texts[0]}' 与 '{texts[1]}' 的相似度: {sim_matrix[0][1]:.4f}")
        print(f"  • '{texts[0]}' 与 '{texts[2]}' 的相似度: {sim_matrix[0][2]:.4f}")
        print(f"  • 可以看到技术类文本的相似度更高")

    except Exception as e:
        print(f"\n⚠️  Embedding 失败: {e}")
        print("  可能原因: API Key 问题或网络问题")


# ════════════════════════════════════════════════════════════
# 3. 本地 Embedding 模型
# ════════════════════════════════════════════════════════════
# 使用 HuggingFace 的本地模型，完全免费。

def demo_local_embeddings():
    """使用 HuggingFace 本地 Embedding 模型"""
    print("\n" + "=" * 50)
    print("📌 示例 3: HuggingFace 本地 Embeddings")
    print("=" * 50)

    print("""
🤗 免费方案：使用 HuggingFace Embeddings

安装:
    pip install langchain-huggingface sentence-transformers

使用:
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="shibing624/text2vec-base-chinese",  # 中文优化
        # model_name="BAAI/bge-small-zh-v1.5",           # 另一个中文模型
        # model_name="all-MiniLM-L6-v2",                 # 英文轻量模型
    )

    vector = embeddings.embed_query("你好世界")
    print(f"维度: {len(vector)}")

常用中文 Embedding 模型:
    • shibing624/text2vec-base-chinese  (314MB, 很均衡)
    • BAAI/bge-small-zh-v1.5            (33MB, 轻量快速)
    • BAAI/bge-large-zh-v1.5            (1.3GB, 最精确)
    • moka-ai/m3e-base                  (300MB, 中文优化)

注意：首次使用会自动下载模型到 ~/.cache/huggingface/
    """)

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        import time

        print("正在下载/加载模型（首次需要下载，可能需要几分钟）...")
        start = time.time()

        embeddings = HuggingFaceEmbeddings(
            model_name="shibing624/text2vec-base-chinese",
            model_kwargs={'device': 'cpu'},  # 如果没有 GPU 用 cpu
            encode_kwargs={'normalize_embeddings': True},
        )

        vector = embeddings.embed_query("你好世界")
        print(f"✅ 成功！耗时: {time.time()-start:.1f} 秒")
        print(f"  向量维度: {len(vector)}")

    except ImportError:
        print("\n⚠️  需要安装: pip install langchain-huggingface sentence-transformers")
    except Exception as e:
        print(f"\n⚠️  加载失败: {e}")
        print("  可能原因: 网络问题，模型下载失败")


# ════════════════════════════════════════════════════════════
# 4. 缓存 Embedding（提高效率）
# ════════════════════════════════════════════════════════════

def demo_cache_embeddings():
    """缓存的 Embeddings 包装器"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 缓存 Embeddings")
    print("=" * 50)

    print("""
💡 问题：每次 Embedding 都要调用 API，成本高、速度慢

💡 解决方案：使用 CacheBackedEmbeddings

用法:
    from langchain.embeddings import CacheBackedEmbeddings
    from langchain.storage import LocalFileStore

    underlying_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = LocalFileStore("./embedding_cache/")

    cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
        underlying_embeddings=underlying_embeddings,
        document_embedding_cache=store,
        namespace="my_embeddings",
    )

    # 第一次调用会实际请求 API，之后从本地缓存读取
    vector = cached_embeddings.embed_query("LangChain 框架")
    # 第二次调用相同的文本，直接返回缓存结果，零延迟

优点:
    ✅ 大幅提高重复查询速度
    ✅ 节省 API 调用费用
    ✅ 支持多种缓存后端（本地文件、Redis、内存）
    """)


# ════════════════════════════════════════════════════════════
# 5. Embedding 模型选择指南
# ════════════════════════════════════════════════════════════

def demo_model_guide():
    """如何选择 Embedding 模型"""
    print("\n" + "=" * 50)
    print("📌 示例 5: Embedding 模型选择指南")
    print("=" * 50)

    print("""
🎯 如何选 Embedding 模型？

┌──────────────┬────────────┬──────────┬──────────────┐
│ 模型          │ 维度        │ 语言      │ 费用           │
├──────────────┼────────────┼──────────┼──────────────┤
│ OpenAI 3-small│ 512-1536   │ 多语言    │ 💰 很低       │
│ OpenAI 3-large│ 256-3072   │ 多语言    │ 💰💰 中等     │
│ text2vec      │ 768        │ 中文优先  │ 🆓 免费       │
│ bge-small-zh  │ 512        │ 中文优先  │ 🆓 免费       │
│ bge-large-zh  │ 1024       │ 中文优先  │ 🆓 免费       │
│ all-MiniLM-L6 │ 384        │ 英文      │ 🆓 免费       │
└──────────────┴────────────┴──────────┴──────────────┘

选择建议:
  • 学习/原型: 先用 OpenAI text-embedding-3-small（最省事）
  • 中文应用: shibing624/text2vec-base-chinese（免费且效果好）
  • 生产环境: 先比较几个模型的准确率再定
  • 预算有限: 本地模型 + CacheBackedEmbeddings

⚠️ 注意:
  Embedding 模型的"语义理解"能力不如 LLM
  它只是把文本映射到向量空间，不"理解"内容
  所以 学术论文中常说的"表示学习"就是 embedding
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   RAG 03 - 嵌入向量 (Embeddings)")
    print("🌟" * 20)

    demo_embedding_concept()
    demo_openai_embeddings()
    demo_local_embeddings()
    demo_cache_embeddings()
    demo_model_guide()

    print("\n" + "─" * 50)
    print("✅ 模块 03_embeddings 执行完毕")
    print("📌 下一节: 04_vector_store_retrieval.py - 向量存储与检索")
    print("─" * 50)


if __name__ == "__main__":
    run()
