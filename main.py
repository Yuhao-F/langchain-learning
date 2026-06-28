"""
LangChain 学习项目 - 主入口
=============================

运行方式：
    python main.py              # 查看所有模块说明
    python main.py --run 01     # 运行第 1 个模块
    python main.py --list       # 列出所有模块

学习路径推荐：
    01_basics  →  02_rag  →  03_agents  →  04_memory  →  05_advanced
    (基础)        (检索增强)   (智能体)      (记忆)        (进阶)
"""

import sys
import argparse
from pathlib import Path

# ── 模块注册表 ──────────────────────────────────────────────
# 每个模块包含：标题、描述、文件列表、前置知识
MODULES = [
    {
        "id": "01",
        "title": "基础入门",
        "description": "LLM 调用、提示词模板、链式调用",
        "prerequisite": "Python 基础",
        "files": [
            "01_basics/01_llm_basics.py",
            "01_basics/02_prompt_templates.py",
            "01_basics/03_chains.py",
        ],
    },
    {
        "id": "02",
        "title": "RAG 检索增强生成",
        "description": "文档加载、文本分割、向量存储、检索问答",
        "prerequisite": "模块 01",
        "files": [
            "02_rag/01_document_loading.py",
            "02_rag/02_text_splitting.py",
            "02_rag/03_embeddings.py",
            "02_rag/04_vector_store_retrieval.py",
        ],
    },
    {
        "id": "03",
        "title": "Agent 智能体",
        "description": "ReAct 智能体、工具调用、自定义工具",
        "prerequisite": "模块 01",
        "files": [
            "03_agents/01_simple_agent.py",
            "03_agents/02_custom_agent.py",
        ],
    },
    {
        "id": "04",
        "title": "对话记忆",
        "description": "各种 Memory 组件及其在对话中的应用",
        "prerequisite": "模块 01",
        "files": [
            "04_memory/01_conversation_memory.py",
        ],
    },
    {
        "id": "05",
        "title": "进阶特性",
        "description": "流式输出、回调机制、LCEL 管道",
        "prerequisite": "模块 01-04",
        "files": [
            "05_advanced/01_streaming.py",
            "05_advanced/02_callbacks.py",
        ],
    },
]


def list_modules():
    """列出所有学习模块"""
    print("=" * 60)
    print("          LangChain 学习项目 - 模块导航")
    print("=" * 60)
    for mod in MODULES:
        print(f"\n📘 模块 {mod['id']}: {mod['title']}")
        print(f"   描述: {mod['description']}")
        print(f"   前置: {mod['prerequisite']}")
        print(f"   文件:")
        for f in mod["files"]:
            print(f"     └─ {f}")
    print("\n" + "=" * 60)
    print("💡 推荐学习顺序: 01 → 02 → 03 → 04 → 05")


def run_module(module_id: str):
    """运行指定模块中的所有文件"""
    mod = next((m for m in MODULES if m["id"] == module_id), None)
    if not mod:
        print(f"❌ 未找到模块 {module_id}")
        print("可用模块: " + ", ".join(m["id"] for m in MODULES))
        return

    print(f"\n🚀 运行模块 {mod['id']}: {mod['title']}")
    print("=" * 50)

    for filepath in mod["files"]:
        full_path = Path(__file__).parent / filepath
        if not full_path.exists():
            print(f"⚠️  文件不存在: {filepath}")
            continue

        print(f"\n📄 执行: {filepath}")
        print("-" * 40)
        try:
            # 使用 exec 执行文件内容
            with open(full_path, encoding="utf-8") as f:
                code = f.read()
            # 将文件名注入局部变量，方便调试
            exec(code, {"__file__": str(full_path), "__name__": "__main__"})
        except Exception as e:
            print(f"❌ 执行出错: {e}")


def main():
    parser = argparse.ArgumentParser(description="LangChain 学习项目启动器")
    parser.add_argument("--run", type=str, help="运行指定模块 (01-05)")
    parser.add_argument("--list", action="store_true", help="列出所有模块")
    args = parser.parse_args()

    if args.list:
        list_modules()
    elif args.run:
        run_module(args.run)
    else:
        # 无参数时显示导航
        list_modules()
        print("\n💡 使用 python main.py --run 01 来运行模块 01")
        print("   python main.py --list 查看所有模块")


if __name__ == "__main__":
    main()
