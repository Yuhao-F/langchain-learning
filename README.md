# 🦜️🔗 LangChain 学习项目

一个由浅入深的 LangChain 学习教程，涵盖从基础到进阶的核心概念。

## 📋 目录结构

```
langchain-learning/
├── main.py                      # 项目入口（导航和运行模块）
├── requirements.txt             # 依赖包
├── .env.example                 # 环境变量模板
├── .env                         # 你的 API Key 配置（需自行创建）
│
├── 01_basics/                   # 📘 基础入门
│   ├── 01_llm_basics.py         #   LLM 调用、ChatModel 消息类型
│   ├── 02_prompt_templates.py   #   PromptTemplate、Few-shot
│   └── 03_chains.py             #   LCEL、条件分支、并行链
│
├── 02_rag/                      # 📗 检索增强生成（RAG）
│   ├── 01_document_loading.py   #   文档加载（TextLoader、PDF等）
│   ├── 02_text_splitting.py     #   文本分割策略
│   ├── 03_embeddings.py         #   嵌入向量（OpenAI/HuggingFace）
│   └── 04_vector_store_retrieval.py  # 向量存储 + 完整 RAG 问答
│
├── 03_agents/                   # 📕 AI 智能体
│   ├── 01_simple_agent.py       #   ReAct 智能体基础
│   └── 02_custom_agent.py       #   自定义工具与高级 Agent
│
├── 04_memory/                   # 📙 对话记忆
│   └── 01_conversation_memory.py  # 各种 Memory 组件
│
└── 05_advanced/                 # 📚 进阶特性
    ├── 01_streaming.py          #   流式输出
    └── 02_callbacks.py          #   回调机制
```

## 🚀 快速开始

### 1. 安装依赖

```bash
# 推荐使用虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
# OPENAI_API_KEY=你的 OpenAI API Key
```

> 💡 **不想付费？** 可以使用 Ollama 本地模型：
> 1. 安装 [Ollama](https://ollama.com)
> 2. `ollama pull qwen2.5:7b`
> 3. 在代码中使用 `from langchain_ollama import ChatOllama`

### 3. 开始学习

```bash
# 查看所有模块
python main.py

# 运行模块 1（基础入门）
python main.py --run 01

# 运行模块 2（RAG）
python main.py --run 02
```

## 📖 学习路径

推荐按以下顺序学习：

| 模块 | 名称 | 主要内容 | 预计时间 |
|------|------|---------|---------|
| 01 | 基础入门 | LLM 调用、提示词模板、链式调用 | 1-2 小时 |
| 02 | RAG | 文档加载、分割、嵌入、向量检索 | 2-3 小时 |
| 03 | 智能体 | ReAct 循环、工具调用、自定义 Agent | 1-2 小时 |
| 04 | 对话记忆 | 缓冲记忆、摘要记忆、LangGraph 持久化 | 1 小时 |
| 05 | 进阶特性 | 流式输出、回调机制 | 1 小时 |

## 🧠 核心概念速查

| 概念 | 说明 | 类比 |
|------|------|------|
| **ChatModel** | 与 LLM 交互的接口 | 打电话给 AI |
| **PromptTemplate** | 模板化的提示词 | 填空作文 |
| **LCEL** | LangChain 表达式语言 (`\|`) | Unix 管道 |
| **RAG** | 检索 + 生成 | 开卷考试 |
| **Agent** | 能调用工具的 AI | 实习生 |
| **Memory** | 对话记忆 | 记事本 |
| **Callback** | 事件回调 | 监控摄像头 |
| **Streaming** | 流式输出 | 看直播 |

## 🔧 常见问题

**Q: 没有 OpenAI API Key 怎么办？**
A: 用 Ollama + 本地模型完全免费，参考上面的说明。

**Q: 代码报错怎么办？**
A: 每个 py 文件都包含 try/except，即使 API 调用失败也能阅读代码逻辑。

**Q: 如何切换到其他模型？**
A: 修改模型实例化代码，例如：
```python
# 改用 DeepSeek
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_BASE_URL"),
)

# 改用 Ollama
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen2.5:7b")
```

## 📚 推荐资源

- [LangChain 官方文档](https://python.langchain.com/)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [Smith (LangSmith)](https://smith.langchain.com/)

---

**Happy Learning! 🚀**
