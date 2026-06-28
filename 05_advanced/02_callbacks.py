"""
=============================
02 - 回调机制 (Callbacks)
=============================

📖 本节学习目标：
    1. LangChain 的事件系统
    2. 常用的回调事件
    3. 自定义回调处理器
    4. 日志、监控、调试的实际应用

回调机制是 LangChain 的"钩子系统"，让你能在特定事件
发生时执行自定义代码 —— 日志记录、性能监控、调试等。
"""

import os
from dotenv import load_dotenv
load_dotenv()


# ════════════════════════════════════════════════════════════
# 1. 回调事件概览
# ════════════════════════════════════════════════════════════

def demo_callback_concept():
    """回调事件概览"""
    print("\n" + "=" * 50)
    print("📌 示例 1: 回调事件概览")
    print("=" * 50)

    print("""
🪝 LangChain 回调事件分类:

LLM 相关:
  on_llm_start      - LLM 开始调用
  on_llm_new_token  - 生成新 token（流式）
  on_llm_end        - LLM 调用完成
  on_llm_error      - LLM 调用出错

Chain 相关:
  on_chain_start    - 链开始执行
  on_chain_end      - 链执行完成
  on_chain_error    - 链执行出错

工具相关:
  on_tool_start     - 工具开始调用
  on_tool_end       - 工具调用完成
  on_tool_error     - 工具调用出错

Retriever 相关:
  on_retriever_start   - 检索开始
  on_retriever_end     - 检索完成

📌 应用场景:
  • 日志记录     - 记录每次调用的耗时和结果
  • 性能监控     - 追踪各个组件的性能指标
  • 调试排错     - 查看中间步骤的详细数据
  • 用户界面     - 流式更新 UI
  • 限流控制     - API 调用计数和限流
    """)


# ════════════════════════════════════════════════════════════
# 2. 日志记录回调
# ════════════════════════════════════════════════════════════

def demo_logging_callback():
    """日志记录回调"""
    print("\n" + "=" * 50)
    print("📌 示例 2: 日志记录回调")
    print("=" * 50)

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from datetime import datetime

    # ── 日志记录回调 ──────────────────────────────────────
    class LoggingCallback(BaseCallbackHandler):
        """记录每次 LLM 调用的日志"""

        def __init__(self):
            self.logs = []

        def on_llm_start(self, serialized, prompts, **kwargs):
            entry = {
                "event": "LLM_START",
                "time": datetime.now().isoformat(),
                "prompts": prompts,
                "model": serialized.get("kwargs", {}).get("model_name", "unknown"),
            }
            self.logs.append(entry)
            print(f"  📋 [{entry['time'][:19]}] 开始调用 LLM...")
            print(f"     Model: {entry['model']}")

        def on_llm_end(self, response, **kwargs):
            entry = {
                "event": "LLM_END",
                "time": datetime.now().isoformat(),
                "token_usage": response.llm_output.get("token_usage", {})
                if response.llm_output else {},
            }
            self.logs.append(entry)
            print(f"  📋 [{entry['time'][:19]}] LLM 调用完成")
            print(f"     Token 用量: {entry['token_usage']}")

        def on_llm_error(self, error, **kwargs):
            entry = {
                "event": "LLM_ERROR",
                "time": datetime.now().isoformat(),
                "error": str(error),
            }
            self.logs.append(entry)
            print(f"  ❌ [{entry['time'][:19]}] LLM 出错: {error}")

        def show_summary(self):
            print(f"\n📊 日志汇总:")
            print(f"  共 {len(self.logs)} 条事件")
            for log in self.logs:
                print(f"  [{log['event']}] {log.get('time', '')[:19]}")

    # ── 使用 ──────────────────────────────────────────────
    logger = LoggingCallback()
    model = ChatOpenAI(
        model="gpt-4o-mini",
        callbacks=[logger],
    )

    print("\n🔍 带日志的 LLM 调用:")
    try:
        response = model.invoke("用一句话介绍回调机制")
        print(f"\n🤖 AI: {response.content}")
        logger.show_summary()
    except Exception as e:
        print(f"⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 3. 性能监控回调
# ════════════════════════════════════════════════════════════

def demo_performance_monitor():
    """性能监控回调"""
    print("\n" + "=" * 50)
    print("📌 示例 3: 性能监控回调")
    print("=" * 50)

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_openai import ChatOpenAI
    import time

    # ── 性能监控回调 ──────────────────────────────────────
    class PerformanceMonitor(BaseCallbackHandler):
        """监控 LLM 调用的性能指标"""

        def __init__(self):
            self.timings = {}
            self.total_tokens = 0
            self.total_cost = 0.0

        def on_llm_start(self, serialized, prompts, **kwargs):
            self._start_time = time.time()

        def on_llm_end(self, response, **kwargs):
            elapsed = time.time() - self._start_time

            # 计算 token 和费用（大致估算）
            if response.llm_output and "token_usage" in response.llm_output:
                usage = response.llm_output["token_usage"]
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)
                total = usage.get("total_tokens", 0)

                # gpt-4o-mini 价格: $0.15/1M input, $0.60/1M output
                cost = (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000

                self.total_tokens += total
                self.total_cost += cost

                print(f"  ⏱  {elapsed:.2f}s | Tokens: {total} | 费用: ${cost:.6f}")
            else:
                print(f"  ⏱  {elapsed:.2f}s")

        def show_report(self):
            print(f"\n📊 性能报告:")
            print(f"  • 总耗时: 统计中...")
            print(f"  • 总 Tokens: {self.total_tokens}")
            print(f"  • 总费用: ${self.total_cost:.6f}")
            print(f"  • 平均每次调用: {self.total_tokens} tokens")

    # ── 使用 ──────────────────────────────────────────────
    monitor = PerformanceMonitor()
    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        callbacks=[monitor],
    )

    print("\n⏱  性能监控:")
    prompts = [
        "什么是机器学习？",
        "Python 有哪些优点？",
        "解释什么是 API",
    ]

    for p in prompts:
        print(f"\n  📝: {p}")
        try:
            model.invoke(p)
        except Exception as e:
            print(f"  ⚠️: {e}")

    monitor.show_report()


# ════════════════════════════════════════════════════════════
# 4. 链的回调
# ════════════════════════════════════════════════════════════

def demo_chain_callbacks():
    """在链中使用回调"""
    print("\n" + "=" * 50)
    print("📌 示例 4: 链的回调")
    print("=" * 50)

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI

    # ── 链生命周期回调 ──────────────────────────────────
    class ChainDebugger(BaseCallbackHandler):
        """调试链的执行过程"""

        def on_chain_start(self, serialized, inputs, **kwargs):
            chain_name = serialized.get("name", "UnknownChain")
            print(f"\n  🔗 [Chain 启动] {chain_name}")
            if isinstance(inputs, dict):
                for k, v in inputs.items():
                    if isinstance(v, str):
                        print(f"     输入 {k}: {v[:50]}...")

        def on_chain_end(self, outputs, **kwargs):
            if isinstance(outputs, dict):
                for k, v in outputs.items():
                    if isinstance(v, str):
                        print(f"  ✅ [Chain 完成] {k}: {v[:50]}...")
            else:
                output_str = str(outputs)[:50]
                print(f"  ✅ [Chain 完成] {output_str}")

        def on_chain_error(self, error, **kwargs):
            print(f"  ❌ [Chain 错误] {error}")

    # ── 构建链 ──────────────────────────────────────────
    debugger = ChainDebugger()

    prompt = ChatPromptTemplate.from_template("写一句话关于{topic}。")
    model = ChatOpenAI(model="gpt-4o-mini", callbacks=[debugger])
    parser = StrOutputParser()

    chain = prompt | model | parser

    print("\n🔍 调试链的执行:")
    try:
        result = chain.invoke(
            {"topic": "回调机制"},
            config={"callbacks": [debugger]},  # 也可以在调用时传入
        )
        print(f"\n🤖 最终结果: {result}")
    except Exception as e:
        print(f"⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 5. 回调管理器与标签
# ════════════════════════════════════════════════════════════

def demo_callback_tags():
    """使用标签和元数据过滤回调"""
    print("\n" + "=" * 50)
    print("📌 示例 5: 标签与元数据")
    print("=" * 50)

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_openai import ChatOpenAI

    # ── 按标签过滤的回调 ──────────────────────────────────
    class TaggedCallback(BaseCallbackHandler):
        """只处理带特定标签的事件"""

        def __init__(self, tag_filter=None):
            self.tag_filter = tag_filter or []

        def on_llm_start(self, serialized, prompts, **kwargs):
            tags = kwargs.get("tags", [])
            if not self.tag_filter or any(t in tags for t in self.tag_filter):
                print(f"  🏷️  标签: {tags} | 开始 LLM 调用")

        def on_llm_end(self, response, **kwargs):
            tags = kwargs.get("tags", [])
            if not self.tag_filter or any(t in tags for t in self.tag_filter):
                print(f"  🏷️  标签: {tags} | LLM 调用完成")

    # ── 使用标签 ──────────────────────────────────────────
    callback = TaggedCallback(tag_filter=["重要", "debug"])

    # 方式 1: 在模型级别添加标签
    model1 = ChatOpenAI(
        model="gpt-4o-mini",
        tags=["重要"],
        callbacks=[callback],
    )

    # 方式 2: 在调用时添加标签
    model2 = ChatOpenAI(
        model="gpt-4o-mini",
        callbacks=[callback],
    )

    print("\n🏷️  标签过滤示例:")
    try:
        model1.invoke("这是带标签的调用")
        model2.invoke("这是普通调用", config={"tags": ["debug"]})
        model2.invoke("这是另一个普通调用")  # 不会触发回调
    except Exception as e:
        print(f"⚠️  出错: {e}")


# ════════════════════════════════════════════════════════════
# 6. 实用回调模式
# ════════════════════════════════════════════════════════════

def demo_practical_patterns():
    """实用回调模式"""
    print("\n" + "=" * 50)
    print("📌 示例 6: 实用回调模式总结")
    print("=" * 50)

    print("""
🛠️  实用回调模式:

1️⃣ 重试回调
   class RetryHandler(BaseCallbackHandler):
       def on_llm_error(self, error, **kwargs):
           # 发生错误时自动重试
           if "rate_limit" in str(error).lower():
               time.sleep(5)
               # 触发重试逻辑

2️⃣ 进度条回调
   class ProgressBarHandler(BaseCallbackHandler):
       def on_llm_start(self, **kwargs):
           self.progress_bar = tqdm(total=100)
       def on_llm_new_token(self, token, **kwargs):
           self.progress_bar.update(1)

3️⃣ 审计日志回调
   class AuditHandler(BaseCallbackHandler):
       def on_llm_start(self, serialized, prompts, **kwargs):
           # 记录谁在什么时间调用了什么模型
           db.save(audit_log={
               "user": get_current_user(),
               "model": serialized,
               "prompt": prompts,
               "time": datetime.now(),
           })

4️⃣ 限流回调
   class RateLimitHandler(BaseCallbackHandler):
       def __init__(self, max_calls_per_minute=60):
           self.calls = []
           self.max_calls = max_calls_per_minute
       def on_llm_start(self, **kwargs):
           now = time.time()
           self.calls = [c for c in self.calls if now - c < 60]
           if len(self.calls) >= self.max_calls:
               raise Exception("达到速率限制")

5️⃣ 结果缓存回调
   class CacheHandler(BaseCallbackHandler):
       def __init__(self):
           self.cache = {}
       def on_llm_start(self, serialized, prompts, **kwargs):
           prompt_text = str(prompts)
           if prompt_text in self.cache:
               return self.cache[prompt_text]  # 跳过 LLM 调用

💡 最佳实践:
  • 一个回调只做一件事（单一职责）
  • 不要在生产环境的回调中做耗时操作
  • 使用标签和元数据来过滤回调事件
  • 异步回调用 async def 定义
    """)


# ════════════════════════════════════════════════════════════
# 运行
# ════════════════════════════════════════════════════════════

def run():
    print("\n" + "🌟" * 20)
    print("   05 Advanced 02 - 回调机制 (Callbacks)")
    print("🌟" * 20)

    demo_callback_concept()
    demo_logging_callback()
    demo_performance_monitor()
    demo_chain_callbacks()
    demo_callback_tags()
    demo_practical_patterns()

    print("\n" + "─" * 50)
    print("✅ 所有模块学习完成！🎉🎉🎉")
    print("📌 回顾: python main.py --list 查看所有模块")
    print("📌 运行: python main.py --run 01 重新学习")
    print("─" * 50)


if __name__ == "__main__":
    run()
