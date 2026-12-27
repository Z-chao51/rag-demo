#!/usr/bin/env python3
"""运行 RAG Demo 的 30 题离线评估集并输出指标与失败案例。

先启动服务，再执行：

    python scripts/evaluate.py --base-url http://127.0.0.1:8000

脚本只依赖 Python 标准库。它会调用 /api/ask，优先使用接口返回的
retrieved_chunks 计算检索指标，使用 sources 和 citations 校验引用完整性。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path(__file__).with_name("eval_dataset.json")
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"
REFUSAL_ANSWER = "根据现有资料无法回答"


def normalize(text: str) -> str:
    """用于确定性答案检查的轻量归一化。"""

    return re.sub(r"[\s\u3000，。！？；：、,.!?;:()（）\[\]{}《》\"'“”‘’]", "", text.lower())


def request_json(base_url: str, question: str, top_k: int, timeout: float) -> tuple[dict[str, Any], float]:
    payload = json.dumps({"question": question, "top_k": top_k}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/ask",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            data = json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body)
        except json.JSONDecodeError:
            detail = body
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(str(exc)) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not isinstance(data, dict):
        raise RuntimeError("接口返回不是 JSON 对象")
    return data, elapsed_ms


def unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def source_names(records: list[dict[str, Any]]) -> list[str]:
    return unique([str(record.get("source", "")) for record in records])


def answer_correct(item: dict[str, Any], response: dict[str, Any]) -> bool:
    answer = str(response.get("answer", ""))
    expected_refusal = bool(item.get("should_refuse"))
    if expected_refusal:
        return REFUSAL_ANSWER in answer and not response.get("citations")
    normalized_answer = normalize(answer)
    keywords = [normalize(str(keyword)) for keyword in item.get("answer_keywords", []) if keyword]
    return bool(keywords) and all(keyword in normalized_answer for keyword in keywords)


def citation_complete(
    item: dict[str, Any],
    response: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[bool, str]:
    citations = response.get("citations") or []
    sources = response.get("sources") or []
    retrieved_ids = {str(record.get("chunk_id", "")) for record in retrieved_chunks}
    source_ids = [str(record.get("chunk_id", "")) for record in sources]
    valid_shape = bool(citations == source_ids) and all(
        record.get("chunk_id") in retrieved_ids
        and bool(record.get("source"))
        and bool(record.get("content"))
        for record in sources
    )
    if item.get("should_refuse"):
        return bool(valid_shape and not citations and REFUSAL_ANSWER in str(response.get("answer", ""))), "拒答无引用"
    expected_documents = set(item.get("expected_documents", []))
    cited_documents = set(source_names(sources))
    complete = bool(valid_shape and expected_documents.intersection(cited_documents))
    if not valid_shape:
        return False, "存在无效或未回查的引用"
    if not complete:
        return False, "引用没有覆盖标准答案对应文档"
    return True, "引用完整"


def evaluate_item(
    item: dict[str, Any],
    response: dict[str, Any] | None,
    latency_ms: float | None,
    error: str | None,
    top_k: int,
) -> dict[str, Any]:
    expected_documents = set(item.get("expected_documents", []))
    retrieved_chunks = [] if response is None else list(response.get("retrieved_chunks") or response.get("sources") or [])
    retrieved_documents = set(source_names(retrieved_chunks))
    if expected_documents:
        hit_count = len(expected_documents.intersection(retrieved_documents))
        recall = hit_count / len(expected_documents)
        precision = hit_count / len(retrieved_documents) if retrieved_documents else 0.0
    else:
        recall = None
        precision = None

    answer_ok = False if response is None else answer_correct(item, response)
    citation_ok, citation_reason = (
        (False, "接口调用失败")
        if response is None
        else citation_complete(item, response, retrieved_chunks)
    )
    refusal_ok = bool(
        response
        and item.get("should_refuse")
        and REFUSAL_ANSWER in str(response.get("answer", ""))
        and not response.get("citations")
    )
    failures: list[str] = []
    if error:
        failures.append(error)
    if expected_documents and recall < 1.0:
        failures.append(f"Recall@{top_k} 未命中全部文档")
    if expected_documents and precision < 1.0:
        failures.append(
            f"Precision@{top_k} 无检索结果"
            if not retrieved_documents
            else f"Precision@{top_k} 包含非标准文档"
        )
    if not answer_ok:
        failures.append("答案与标准答案关键词不一致")
    if not citation_ok:
        failures.append(citation_reason)
    if item.get("should_refuse") and not refusal_ok:
        failures.append("拒答结果不正确")

    return {
        "id": item["id"],
        "question": item["question"],
        "standard_answer": item["standard_answer"],
        "expected_documents": sorted(expected_documents),
        "retrieved_documents": sorted(retrieved_documents),
        "retrieved_count": len(retrieved_chunks),
        "recall_at_k": recall,
        "precision_at_k": precision,
        "answer_correct": answer_ok,
        "citation_complete": citation_ok,
        "refusal_expected": bool(item.get("should_refuse")),
        "refusal_correct": refusal_ok if item.get("should_refuse") else None,
        "latency_ms": latency_ms,
        "error": error,
        "response": response,
        "failures": failures,
    }


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def run_evaluation(
    base_url: str,
    dataset_path: Path,
    output_dir: Path,
    top_k: int,
    timeout: float,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = dataset.get("questions", [])
    if len(questions) != 30:
        raise ValueError(f"测试集应为 30 题，实际为 {len(questions)} 题")

    results: list[dict[str, Any]] = []
    for index, item in enumerate(questions, start=1):
        print(f"[{index:02d}/{len(questions)}] {item['question']}", flush=True)
        try:
            response, latency_ms = request_json(base_url, item["question"], top_k, timeout)
            result = evaluate_item(item, response, latency_ms, None, top_k)
        except Exception as exc:  # 评估继续执行，失败请求进入失败报告
            result = evaluate_item(item, None, None, str(exc), top_k)
        results.append(result)

    answerable = [item for item in results if item["expected_documents"]]
    no_answer = [item for item in results if item["refusal_expected"]]
    latencies = [float(item["latency_ms"]) for item in results if item["latency_ms"] is not None]
    metrics = {
        f"recall_at_{top_k}": mean([float(item["recall_at_k"]) for item in answerable]),
        f"precision_at_{top_k}": mean([float(item["precision_at_k"]) for item in answerable]),
        "answer_accuracy": mean([1.0 if item["answer_correct"] else 0.0 for item in results]),
        "citation_completeness": mean([1.0 if item["citation_complete"] else 0.0 for item in results]),
        "correct_refusal_rate": mean([1.0 if item["refusal_correct"] else 0.0 for item in no_answer]),
        "average_latency_ms": mean(latencies),
        "question_count": len(results),
        "answerable_count": len(answerable),
        "no_answer_count": len(no_answer),
        "failure_count": sum(bool(item["failures"]) for item in results),
    }
    failures = [item for item in results if item["failures"]]
    report = {
        "dataset": str(dataset_path),
        "base_url": base_url,
        "top_k": top_k,
        "metrics": metrics,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failure_lines = [
        "# RAG Demo 失败案例报告",
        "",
        f"评估接口为 `{base_url}`，测试集共 {len(results)} 题，失败 {len(failures)} 题。",
        "",
        "## 指标",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
    ]
    for key, value in metrics.items():
        if isinstance(value, float):
            display = f"{value:.4f}"
        else:
            display = str(value)
        failure_lines.append(f"| {key} | {display} |")
    failure_lines.extend(["", "## 失败案例", ""])
    if not failures:
        failure_lines.append("没有失败案例。")
    for item in failures:
        response = item.get("response") or {}
        failure_lines.extend(
            [
                f"### {item['id']} {item['question']}",
                "",
                f"标准答案：{item['standard_answer']}",
                f"实际答案：{response.get('answer', item.get('error') or '无')}",
                f"应命中文档：{', '.join(item['expected_documents']) or '无'}",
                f"实际命中文档：{', '.join(item['retrieved_documents']) or '无'}",
                f"引用完整性：{'通过' if item['citation_complete'] else '失败'}",
                f"失败原因：{'；'.join(item['failures'])}",
                f"耗时：{item['latency_ms'] if item['latency_ms'] is not None else '无'} ms",
                "",
            ]
        )
    (output_dir / "failure_cases.md").write_text("\n".join(failure_lines), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"完整结果：{output_dir / 'evaluation_results.json'}")
    print(f"失败报告：{output_dir / 'failure_cases.md'}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 RAG Demo 30 题评估集")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="FastAPI 服务地址")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="评估 JSON 文件路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="报告输出目录")
    parser.add_argument("--top-k", type=int, default=4, choices=range(1, 9), help="检索 K 值")
    parser.add_argument("--timeout", type=float, default=120.0, help="单题请求超时时间，单位为秒")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_evaluation(args.base_url, args.dataset, args.output_dir, args.top_k, args.timeout)
    except Exception as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
