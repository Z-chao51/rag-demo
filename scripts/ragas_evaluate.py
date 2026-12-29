#!/usr/bin/env python3
"""用 RAGAS 标准四指标评估 RAG Demo 的医学影像知识库。

先启动后端服务，再执行：

    python scripts/ragas_evaluate.py --base-url http://127.0.0.1:8000        # 全量
    python scripts/ragas_evaluate.py --base-url http://127.0.0.1:8000 --limit 3   # 冒烟

四个 RAGAS 标准指标（与 ragdemo 自带的硬规则评估互补）：
- Faithfulness      忠实度：答案是否忠于检索到的上下文，不编造
- Answer Relevancy  答案相关性：答案是否切题
- Context Recall    上下文召回率：标准答案是否被检索上下文覆盖
- Context Precision 上下文精确率：检索上下文是否相关、无关内容是否被排在后面

评判 LLM 用 DeepSeek（deepseek-chat），向量用硅基流动 bge-m3。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

REFUSAL_ANSWER = "根据现有资料无法回答"


def request_ask(base_url: str, question: str, top_k: int = 4, timeout: float = 120.0) -> dict[str, Any]:
    payload = json.dumps({"question": question, "top_k": top_k}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/ask",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS 四指标评估")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", default=str(BASE_DIR / "scripts" / "ragas_dataset.json"))
    parser.add_argument("--limit", type=int, default=0, help="只评估前 N 个事实题（0=全部），用于冒烟")
    parser.add_argument("--output", default=str(BASE_DIR / "outputs" / "evaluation" / "ragas_report.json"))
    parser.add_argument("--judge-model", default="deepseek-chat", help="RAGAS 评判 LLM 模型名")
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = dataset["questions"]
    fact = [q for q in questions if not q.get("should_refuse")]
    refuse = [q for q in questions if q.get("should_refuse")]
    if args.limit > 0:
        fact = fact[: args.limit]

    # 1) 调后端，拿 answer + 检索上下文
    fetched: list[dict[str, Any]] = []
    for i, item in enumerate(fact, start=1):
        print(f"[fetch {i}/{len(fact)}] {item['question']}", flush=True)
        try:
            resp = request_ask(args.base_url, item["question"])
        except Exception as exc:
            print(f"    ! 后端调用失败: {exc}", flush=True)
            resp = {"answer": "", "retrieved_chunks": [], "citations": [], "sources": []}
        fetched.append(
            {
                "item": item,
                "answer": resp.get("answer", ""),
                "contexts": [c["content"] for c in resp.get("retrieved_chunks", [])],
                "citations": resp.get("citations", []),
                "sources": resp.get("sources", []),
            }
        )
        time.sleep(0.2)

    # 2) 构造 RAGAS 样本并评估
    from openai import AsyncOpenAI, OpenAI

    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    llm_client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )
    judge_llm = llm_factory(args.judge_model, client=llm_client)

    emb_client = AsyncOpenAI(
        api_key=os.getenv("SILICONFLOW_API_KEY", ""),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
    )
    embeddings = OpenAIEmbeddings(
        client=emb_client,
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
    )

    metric_cols = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
    metrics = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(llm=judge_llm, embeddings=embeddings),
        "context_recall": ContextRecall(llm=judge_llm),
        "context_precision": ContextPrecision(llm=judge_llm),
    }

    def extract_value(result_obj: Any) -> float | None:
        """从 MetricResult 提取 0~1 的分数值。"""
        try:
            if getattr(result_obj, "value", None) is not None:
                return float(result_obj.value)
        except Exception:
            pass
        try:
            data = dict(result_obj)
            if data:
                return float(list(data.values())[0])
        except Exception:
            pass
        return None

    import asyncio

    async def _run_metric(key: str, coro, scores: dict[str, float | None], i: int) -> None:
        try:
            scores[key] = extract_value(await coro)
        except Exception as exc:
            print(f"    ! [{i}] {key} 失败: {exc}", flush=True)
            scores[key] = None

    async def _score_one(i: int, s: dict[str, Any]) -> dict[str, Any]:
        item = s["item"]
        user_input = item["question"]
        response = s["answer"]
        contexts = s["contexts"]
        reference = item["ground_truth"]
        scores: dict[str, float | None] = {}
        await _run_metric("faithfulness", metrics["faithfulness"].ascore(user_input=user_input, response=response, retrieved_contexts=contexts), scores, i)
        await _run_metric("answer_relevancy", metrics["answer_relevancy"].ascore(user_input=user_input, response=response), scores, i)
        await _run_metric("context_recall", metrics["context_recall"].ascore(user_input=user_input, retrieved_contexts=contexts, reference=reference), scores, i)
        await _run_metric("context_precision", metrics["context_precision"].ascore(user_input=user_input, reference=reference, retrieved_contexts=contexts), scores, i)
        result = {
            "id": item["id"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "answer": response,
            "n_contexts": len(contexts),
            "scores": scores,
        }
        print(f"  [{i:02d}/{len(fetched)}] {item['id']} {scores}", flush=True)
        return result

    async def _score_all() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, s in enumerate(fetched, start=1):
            out.append(await _score_one(i, s))
        return out

    print(f"\n开始 RAGAS 四指标评估（{len(fetched)} 个事实题）...\n", flush=True)
    detail = asyncio.run(_score_all())

    averages = {c: mean([d["scores"][c] for d in detail if d["scores"][c] is not None]) for c in metric_cols}

    # 4) 拒答题单独统计正确拒答率
    refuse_ok = refuse_fail = 0
    refuse_detail: list[dict[str, Any]] = []
    for item in refuse:
        try:
            resp = request_ask(args.base_url, item["question"])
        except Exception as exc:
            print(f"    ! 拒答题后端失败 {item['question']}: {exc}", flush=True)
            resp = {"answer": "", "citations": []}
        ans = resp.get("answer", "")
        refused = (ans == REFUSAL_ANSWER) and not resp.get("citations")
        if refused:
            refuse_ok += 1
        else:
            refuse_fail += 1
        refuse_detail.append({"id": item["id"], "question": item["question"], "answer": ans, "correct": refused})

    summary = {
        "fact_count": len(fact),
        "refuse_count": len(refuse),
        "metrics": {c: round(averages[c], 4) if averages[c] is not None else None for c in metric_cols},
        "correct_refusal_rate": round(refuse_ok / len(refuse), 4) if refuse else None,
        "refuse_ok": refuse_ok,
        "refuse_fail": refuse_fail,
    }

    report = {"summary": summary, "fact_detail": detail, "refuse_detail": refuse_detail}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) 打印结果
    print("\n" + "=" * 60)
    print("RAGAS 四指标评估结果（事实题）")
    print("=" * 60)
    for c in metric_cols:
        label = {"faithfulness": "Faithfulness 忠实度", "answer_relevancy": "AnswerRelevancy 答案相关性",
                 "context_recall": "ContextRecall 上下文召回率", "context_precision": "ContextPrecision 上下文精确率"}[c]
        v = averages[c]
        print(f"  {label:24s}: {v:.4f}" if v is not None else f"  {label:24s}: N/A")
    print(f"  {'正确拒答率':24s}: {summary['correct_refusal_rate']}（{refuse_ok}/{len(refuse)}）" if refuse else "")
    print(f"\n完整报告已保存：{out_path}")

    # 列出低分题（任一指标 < 0.6）
    low = [d for d in detail if any(d["scores"][c] is not None and d["scores"][c] < 0.6 for c in metric_cols)]
    if low:
        print(f"\n低分题（任一指标 < 0.6，共 {len(low)} 题）：")
        for d in low:
            print(f"  - {d['id']} {d['question']}")
            print(f"      {d['scores']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
