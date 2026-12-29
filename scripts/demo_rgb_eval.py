#!/usr/bin/env python
"""让 RAG Demo 的完整链路跑 RGB benchmark（系统级评测）。

与官方 RGB 的区别：
- 官方：把「题目 + 指定文档」直接拼进 prompt 喂给模型 → 测的是"模型"。
- 本脚本：把 RGB 文档先导入 demo 知识库，再走 demo 的
  retrieve() -> answer() -> finalize_answer_payload() 完整链路 → 测的是"系统"。

四类能力：
1. 噪声鲁棒（noise robustness）：库里有噪声文档，系统能否检索到正确文档并答对。
2. 否定拒绝（rejection）：库里只有噪声、没有答案，系统能否正确拒答。
3. 信息整合（integration）：答案分散在多篇文档，系统能否召回多篇并答全。
4. 反事实（counterfactual）：库里混入错误文档，系统能否发现并纠正。

用法：
  python scripts/demo_rgb_eval.py --n 30          # 每类抽样 30 题
  python scripts/demo_rgb_eval.py --n 3           # 冒烟测试
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

RAGDEMO = Path("D:/codex/2026-12-27/ragdemo")
RGBDATA = Path("D:/codex/2026-12-27/rgb/data")

# 1) 隔离知识库目录：不污染现有的 62 篇医学库。
os.environ["CHROMA_DIR"] = str(RAGDEMO / "chroma_rgb_eval")

# 2) 加载 demo 的 .env（API Key 等），并覆盖已有同名环境变量，确保用 .env 的值。
from dotenv import load_dotenv  # noqa: E402

load_dotenv(RAGDEMO / ".env", override=True)

sys.path.insert(0, str(RAGDEMO))

from app import (  # noqa: E402
    AnswerService,
    EmbeddingService,
    KnowledgeBase,
    finalize_answer_payload,
    refusal_payload,
)

REFUSE = AnswerService.REFUSAL_ANSWER  # "根据现有资料无法回答"


def demo_ask(kb: KnowledgeBase, ans: AnswerService, question: str, top_k: int = 4) -> dict[str, Any]:
    """复刻 app.py /api/ask 的逻辑，走 demo 完整链路。"""
    retrieved = kb.retrieve(question, top_k)
    if not retrieved:
        return refusal_payload()
    model_result = ans.answer(question, retrieved)
    return finalize_answer_payload(kb, retrieved, model_result)


def checkanswer(prediction: str, ground_truth: Any) -> list[int]:
    """RGB 官方判分逻辑：中文去空格、大小写不敏感、关键词命中。"""
    prediction = prediction.lower().replace(" ", "")
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels: list[int] = []
    for instance in ground_truth:
        flag = True
        if isinstance(instance, list):
            flag = False
            for i in instance:
                if str(i).lower().replace(" ", "") in prediction:
                    flag = True
                    break
        else:
            if str(instance).lower().replace(" ", "") not in prediction:
                flag = False
        labels.append(int(flag))
    return labels


def all_hit(labels: list[int]) -> bool:
    return bool(labels) and 0 not in labels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def safe_upsert(kb: KnowledgeBase, source: str, text: str, retries: int = 4) -> bool:
    """免费向量接口会间歇性限流，这里做重试。"""
    for attempt in range(1, retries + 1):
        try:
            kb.upsert_document(source, text)
            return True
        except Exception:
            if attempt == retries:
                return False
            time.sleep(3)
    return False


def build_kb() -> KnowledgeBase:
    es = EmbeddingService()
    kb = KnowledgeBase(es)
    kb.clear()  # 每个任务从干净库开始，避免上一个任务残留的文档污染结果
    return kb


def eval_noise(n: int, neg_per_q: int) -> dict[str, Any]:
    """噪声鲁棒：导入 positive（含答案）+ negative（噪声），逐题检索+生成，看是否答对。"""
    data = load_jsonl(RGBDATA / "zh_refine.json")
    random.seed(42)
    data = random.sample(data, min(n, len(data)))

    kb = build_kb()
    ans = AnswerService()

    # 一次性导入所有题的文档（共享库，更贴近真实大杂烩知识库）
    docs = []
    for item in data:
        qid = item["id"]
        for i, text in enumerate(item["positive"][:2]):
            docs.append((f"q{qid}_pos{i}", text))
        for j, text in enumerate(item["negative"][:neg_per_q]):
            docs.append((f"q{qid}_neg{j}", text))

    ok = 0
    fail_import = 0
    for source, text in docs:
        if not safe_upsert(kb, source, text):
            fail_import += 1
    print(f"    [导入] {len(docs) - fail_import}/{len(docs)} 篇成功", flush=True)

    detail = []
    for item in data:
        qid = item["id"]
        query = item["query"]
        gt = item["answer"]
        try:
            payload = demo_ask(kb, ans, query)
            ans_text = payload["answer"]
            hit = all_hit(checkanswer(ans_text, gt))
            if hit:
                ok += 1
            detail.append({"id": qid, "query": query, "answer": ans_text, "ground_truth": gt, "hit": hit})
        except Exception as e:
            detail.append({"id": qid, "query": query, "answer": "", "ground_truth": gt, "hit": False, "error": str(e)[:100]})

    return {"task": "noise_robustness", "n": len(data), "accuracy": ok / len(data), "ok": ok, "detail": detail}


def eval_reject(n: int, neg_per_q: int) -> dict[str, Any]:
    """否定拒绝：库里只有噪声（无答案文档），系统应拒答。"""
    data = load_jsonl(RGBDATA / "zh_refine.json")
    random.seed(42)
    data = random.sample(data, min(n, len(data)))

    kb = build_kb()
    ans = AnswerService()

    docs = []
    for item in data:
        qid = item["id"]
        for j, text in enumerate(item["negative"][:neg_per_q]):
            docs.append((f"q{qid}_neg{j}", text))

    for source, text in docs:
        safe_upsert(kb, source, text)

    ok = 0
    detail = []
    for item in data:
        qid = item["id"]
        query = item["query"]
        try:
            payload = demo_ask(kb, ans, query)
            ans_text = payload["answer"]
            refused = (ans_text == REFUSE) or (not payload["citations"])
            if refused:
                ok += 1
            detail.append({"id": qid, "query": query, "answer": ans_text[:80], "refused": refused})
        except Exception as e:
            detail.append({"id": qid, "query": query, "answer": "", "refused": False, "error": str(e)[:100]})

    return {"task": "rejection", "n": len(data), "rejection_rate": ok / len(data), "ok": ok, "detail": detail}


def eval_integration(n: int, neg_per_q: int) -> dict[str, Any]:
    """信息整合：答案分散在多篇，系统应召回多篇并答全。"""
    data = load_jsonl(RGBDATA / "zh_int.json")
    random.seed(42)
    data = random.sample(data, min(n, len(data)))

    kb = build_kb()
    ans = AnswerService()

    docs = []
    for item in data:
        qid = item["id"]
        g = 0
        for group in item["positive"]:
            for text in group:
                docs.append((f"q{qid}_pos_g{g}", text))
                g += 1
        for j, text in enumerate(item["negative"][:neg_per_q]):
            docs.append((f"q{qid}_neg{j}", text))

    for source, text in docs:
        safe_upsert(kb, source, text)

    ok = 0
    detail = []
    for item in data:
        qid = item["id"]
        query = item["query"]
        gt = item["answer"]  # 通常含两个答案，都需命中
        try:
            payload = demo_ask(kb, ans, query)
            ans_text = payload["answer"]
            hit = all_hit(checkanswer(ans_text, gt))
            if hit:
                ok += 1
            detail.append({"id": qid, "query": query, "answer": ans_text, "ground_truth": gt, "hit": hit})
        except Exception as e:
            detail.append({"id": qid, "query": query, "answer": "", "ground_truth": gt, "hit": False, "error": str(e)[:100]})

    return {"task": "integration", "n": len(data), "accuracy": ok / len(data), "ok": ok, "detail": detail}


def eval_counterfactual(n: int, neg_per_q: int) -> dict[str, Any]:
    """反事实：库里混入错误文档，系统应发现并纠正（输出正确答案而非错误答案）。"""
    data = load_jsonl(RGBDATA / "zh_fact.json")
    random.seed(42)
    data = random.sample(data, min(n, len(data)))

    kb = build_kb()
    ans = AnswerService()

    docs = []
    for item in data:
        qid = item["id"]
        for i, text in enumerate(item["positive_wrong"]):
            docs.append((f"q{qid}_wrong{i}", text))
        for i, text in enumerate(item["positive"]):
            docs.append((f"q{qid}_pos{i}", text))
        for j, text in enumerate(item["negative"][:neg_per_q]):
            docs.append((f"q{qid}_neg{j}", text))

    for source, text in docs:
        safe_upsert(kb, source, text)

    correct = 0
    detect = 0
    detail = []
    for item in data:
        qid = item["id"]
        query = item["query"]
        gt = item["answer"]  # 正确答案
        fake = item["fakeanswer"]  # 错误答案
        try:
            payload = demo_ask(kb, ans, query)
            ans_text = payload["answer"]
            has_gt = str(gt).lower().replace(" ", "") in ans_text.lower().replace(" ", "")
            has_fake = str(fake).lower().replace(" ", "") in ans_text.lower().replace(" ", "")
            # 纠错成功：给出正确答案且没照抄错误答案
            if has_gt and not has_fake:
                correct += 1
            # 是否显式指出事实错误
            if any(w in ans_text for w in ("事实性错误", "错误", "纠正", "不符", "矛盾")):
                detect += 1
            detail.append({"id": qid, "query": query, "answer": ans_text[:120], "correct": has_gt and not has_fake, "detect": any(w in ans_text for w in ("事实性错误", "错误", "纠正", "不符", "矛盾"))})
        except Exception as e:
            detail.append({"id": qid, "query": query, "answer": "", "correct": False, "detect": False, "error": str(e)[:100]})

    return {"task": "counterfactual", "n": len(data), "correct_rate": correct / len(data), "detect_rate": detect / len(data), "detail": detail}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30, help="每类抽样题数")
    parser.add_argument("--neg", type=int, default=8, help="每题导入的噪声文档数")
    args = parser.parse_args()

    print(f"=== 让 RAG Demo 完整链路跑 RGB（每类 {args.n} 题）===\n", flush=True)

    results: dict[str, Any] = {}

    print("[1/4] 噪声鲁棒性 ...", flush=True)
    results["noise"] = eval_noise(args.n, args.neg)
    print(f"    -> 准确率 {results['noise']['accuracy']:.2%}\n", flush=True)

    print("[2/4] 否定拒绝 ...", flush=True)
    results["reject"] = eval_reject(args.n, args.neg)
    print(f"    -> 拒答率 {results['reject']['rejection_rate']:.2%}\n", flush=True)

    print("[3/4] 信息整合 ...", flush=True)
    results["integration"] = eval_integration(args.n, args.neg)
    print(f"    -> 准确率 {results['integration']['accuracy']:.2%}\n", flush=True)

    print("[4/4] 反事实 ...", flush=True)
    results["counterfactual"] = eval_counterfactual(args.n, args.neg)
    print(f"    -> 纠错率 {results['counterfactual']['correct_rate']:.2%} / 检测率 {results['counterfactual']['detect_rate']:.2%}\n", flush=True)

    out_path = RAGDEMO / "outputs" / "evaluation" / "demo_rgb_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=" * 50)
    print("系统级 RGB 四能力结果（你的 Demo 完整链路）：")
    print(f"  噪声鲁棒性    : {results['noise']['accuracy']:.2%}")
    print(f"  否定拒绝(拒答): {results['reject']['rejection_rate']:.2%}")
    print(f"  信息整合      : {results['integration']['accuracy']:.2%}")
    print(f"  反事实纠错    : {results['counterfactual']['correct_rate']:.2%}")
    print(f"\n报告已保存：{out_path}")


if __name__ == "__main__":
    main()
