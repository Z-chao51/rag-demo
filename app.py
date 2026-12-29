"""RAG 知识库问答 Demo 的 FastAPI 后端。

本文件把文档解析、切块、向量入库、BM25 索引、混合检索和回答生成放在一个
容易面试讲解的服务中。向量和回答模型均通过 OpenAI 兼容接口调用。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# 先加载项目目录中的 .env，再计算目录配置，方便直接运行 `uvicorn app:app`。
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

STATIC_DIR = BASE_DIR / "static"
SAMPLE_DIR = BASE_DIR / "sample_docs"
STOPWORDS_FILE = BASE_DIR / "data" / "stopwords_zh.txt"


def resolve_path(value: str | None, default: Path) -> Path:
    """把 .env 中的相对路径解释为项目根目录下的路径。"""

    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


CHROMA_DIR = resolve_path(os.getenv("CHROMA_DIR"), BASE_DIR / "chroma_db")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
RRF_K = 60
# 这是软拒答下限。结果仍会按重排序进入 top_k，只有 top_k 中最高相关度
# 仍低于该值时才拒答，避免误杀 0.4 左右的真实命中。
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.35"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "1.6"))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "1.0"))
EXACT_BM25_MULTIPLIER = float(os.getenv("EXACT_BM25_MULTIPLIER", "1.25"))
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}

if not 0.0 <= MIN_RELEVANCE_SCORE <= 1.0:
    raise ValueError("MIN_RELEVANCE_SCORE 必须位于 0 到 1 之间")
if BM25_WEIGHT <= 0 or VECTOR_WEIGHT <= 0 or EXACT_BM25_MULTIPLIER <= 0:
    raise ValueError("BM25_WEIGHT、VECTOR_WEIGHT 和 EXACT_BM25_MULTIPLIER 必须大于 0")

logger = logging.getLogger("rag_demo")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


class RAGError(Exception):
    """用户可以理解的业务异常。"""


class ConfigError(RAGError):
    """配置缺失或不正确。"""


@dataclass
class ChunkRecord:
    """BM25 索引需要的文本记录。"""

    chunk_id: str
    source: str
    content: str
    chunk_index: int
    total_chunks: int


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_stopwords(path: Path = STOPWORDS_FILE) -> set[str]:
    """加载中文停用词，文件不存在时仍允许服务启动。"""

    if not path.exists():
        return set()
    return {
        line.strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


STOPWORDS = load_stopwords()


def tokenize(text: str) -> list[str]:
    """中文优先的分词，同时保留英文单词、数字和常见术语。"""

    import jieba

    tokens: list[str] = []
    for piece in jieba.lcut(text, HMM=False):
        piece = piece.strip().lower()
        if not piece or piece in STOPWORDS or not re.search(r"[a-z0-9\u4e00-\u9fff]", piece):
            continue
        # 对英文、数字串补充细粒度 token，提升专有名词命中率。
        tokens.append(piece)
        tokens.extend(
            token
            for token in re.findall(r"[a-z0-9][a-z0-9._/-]*", piece)
            if token not in STOPWORDS
        )
    return tokens


def is_exact_query(question: str) -> bool:
    """识别专有名词、数字、编号和版本号类问题，提升 BM25 的融合权重。"""

    normalized = question.lower()
    # 只保留中文标记词。"id""fabric" 等英文词已由下方连续字母数字正则覆盖，
    # 且子串匹配会误伤 provide/video/consider 等含 "id" 的普通英文词。
    marker_terms = ("专有名词", "编号", "型号", "版本", "代码")
    if any(term in normalized for term in marker_terms):
        return True
    # 连续英文、字母数字组合、版本号和带小数的数字，通常需要精确命中。
    return bool(re.search(r"[a-z][a-z0-9._/-]{1,}|\d{2,}|(?:第)?\d+(?:\.\d+)+", normalized))


def split_text(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按约 500 字符切块，尽量回退到句子或换行边界。"""

    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    if max_chars <= overlap:
        raise ValueError("CHUNK_SIZE 必须大于 CHUNK_OVERLAP")

    break_chars = "。！？；\n.!?;"
    chunks: list[str] = []
    start = 0
    text_length = len(normalized)

    while start < text_length:
        target = min(start + max_chars, text_length)
        end = target
        if target < text_length:
            window = normalized[start:target]
            candidates = [window.rfind(char) for char in break_chars]
            nearest = max(candidates)
            # 太靠前的断点会导致大量小块，因此只接受位于窗口后半段的边界。
            if nearest >= int(max_chars * 0.55):
                end = start + nearest + 1

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_length:
            break
        # 重叠区帮助跨块保留上下文，避免句子恰好落在边界时丢失信息。
        start = max(end - overlap, start + 1)

    return chunks


def extract_text(filename: str, content: bytes) -> str:
    """根据文件扩展名解析 PDF、Word、Markdown 和纯文本。"""

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise RAGError("仅支持 PDF、DOCX、Markdown 和纯文本文件")

    if extension == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(page for page in pages if page)
        except Exception as exc:  # pragma: no cover - 由实际 PDF 决定
            raise RAGError(f"PDF 解析失败：{exc}") from exc
    elif extension == ".docx":
        try:
            from docx import Document

            document = Document(io.BytesIO(content))
            parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
            # 表格中的文字也属于原文，避免 Word 报告关键信息丢失。
            for table in document.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            text = "\n".join(parts)
        except Exception as exc:  # pragma: no cover - 由实际 DOCX 决定
            raise RAGError(f"Word 解析失败：{exc}") from exc
    else:
        text = content.decode("utf-8-sig", errors="replace")

    text = text.strip()
    if not text:
        raise RAGError(f"{filename} 没有解析出可用文字")
    return text


class EmbeddingService:
    """调用 SiliconFlow 的 bge-m3 生成 1024 维向量。"""

    def __init__(self) -> None:
        self.api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
        self.base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
        self.model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip()
        self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ConfigError("缺少 SILICONFLOW_API_KEY，请在 .env 中配置")
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=90.0)
            except Exception as exc:  # pragma: no cover - 依赖安装问题
                raise ConfigError(f"初始化 SiliconFlow 客户端失败：{exc}") from exc
        return self._client

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        """分批调用 embedding 接口，并按输入顺序返回向量。"""

        items = list(texts)
        if not items:
            return []
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                response = self.client.embeddings.create(model=self.model, input=batch)
                data = sorted(response.data, key=lambda item: getattr(item, "index", 0))
                if len(data) != len(batch):
                    raise RAGError("向量接口返回数量与文本数量不一致")
                vectors.extend([list(item.embedding) for item in data])
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"调用 SiliconFlow 向量接口失败：{exc}") from exc
        return vectors


class AnswerService:
    """调用 DeepSeek 生成严格基于检索资料的结构化回答。"""

    REFUSAL_ANSWER = "根据现有资料无法回答"

    def __init__(self) -> None:
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ConfigError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置")
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=90.0)
            except Exception as exc:  # pragma: no cover - 依赖安装问题
                raise ConfigError(f"初始化 DeepSeek 客户端失败：{exc}") from exc
        return self._client

    @staticmethod
    def _parse_json_response(content: str) -> dict[str, Any]:
        """解析模型 JSON，兼容偶尔包裹 JSON 的 Markdown 代码围栏。"""

        text = content.strip()
        if text.startswith("```") and text.endswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            # 某些兼容接口会在 JSON 前后附带一句说明，只取最外层对象重试。
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise RAGError("DeepSeek 返回的内容不是合法 JSON")
            try:
                payload = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise RAGError("DeepSeek 返回的内容不是合法 JSON") from exc

        if not isinstance(payload, dict):
            raise RAGError("DeepSeek 返回的 JSON 必须是对象")
        answer = payload.get("answer")
        citations = payload.get("citations")
        if not isinstance(answer, str) or not answer.strip():
            raise RAGError("DeepSeek 返回的 JSON 缺少非空 answer")
        if not isinstance(citations, list):
            raise RAGError("DeepSeek 返回的 JSON 缺少 citations 数组")
        return {
            "answer": answer.strip(),
            "citations": [str(item).strip() for item in citations if str(item).strip()],
        }

    def _messages(self, question: str, records: list[dict[str, Any]], history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
        """构造普通回答和流式回答共用的 JSON 提示词。history 为最近几轮对话（含 role/content）。"""

        references = "\n\n".join(
            f"chunk_id：{record['chunk_id']}\n来源文件：{record['source']}\n{record['content']}"
            for record in records
        )
        system_prompt = (
            "你是一个严谨的知识库问答助手。只能依据用户提供的参考资料回答问题，"
            "不要使用资料之外的常识或猜测。必须只返回一个合法 JSON 对象，不能返回 Markdown、"
            "代码围栏或额外解释。JSON 必须包含 answer 字符串和 citations 字符串数组。"
            "citations 只能填写参考资料中出现的完整 chunk_id，不能填写序号、文件名或自造 ID。"
            f"如果参考资料没有足够信息，answer 必须原样填写‘{self.REFUSAL_ANSWER}’，"
            "citations 必须为空数组。回答使用简洁、清晰的中文。"
        )
        user_prompt = (
            f"参考资料：\n{references}\n\n问题：{question}\n\n"
            "请严格按照 {\"answer\": \"...\", \"citations\": [\"chunk_id\"]} 结构输出。"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        # 把最近几轮对话作为上下文拼进去，帮助模型理解“那/它/这个”等指代。
        for item in (history or []):
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def answer(self, question: str, records: list[dict[str, Any]], history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        """要求模型只返回 answer 和 chunk_id citations。"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=self._messages(question, records, history),
            )
            content = response.choices[0].message.content
            if not content:
                raise RAGError("DeepSeek 返回了空回答")
            return self._parse_json_response(content)
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"调用 DeepSeek 回答接口失败：{exc}") from exc

    @staticmethod
    def _answer_stream_decoder():
        """增量解码流式 JSON 中的 answer 字段，正确处理跨 chunk 的转义。

        返回 (feed, flush) 两个闭包：feed(text) 喂入新文本；flush() 取回并清空
        已解码但尚未输出的增量。相比每次从头正则 + 从头解码，这里每个字符只处理
        一次，避免答案变长时出现的 O(n²) 开销。
        """

        marker = re.compile(r'"answer"\s*:\s*"')
        buf = ""          # 累积尚未解析的字符
        state = "find"    # find：寻找 answer 键；value：在 answer 值内；done：已闭合
        esc = False       # 上一个字符是反斜杠
        uni = ""          # 累积的 \uXXXX
        out: list[str] = []

        def feed(text: str) -> None:
            nonlocal buf, state, esc, uni
            if state == "done":
                return
            buf += text
            if state == "find":
                match = marker.search(buf)
                if not match:
                    # 只保留尾部可能与 marker 前缀部分重叠的字符，避免跨 chunk 漏匹配。
                    buf = buf[-min(len(buf), 20):]
                    return
                state = "value"
                buf = buf[match.end():]
                esc = False
                uni = ""
            while buf:
                ch = buf[0]
                buf = buf[1:]
                if uni:
                    uni += ch
                    if len(uni) == 6:  # \uXXXX 共 6 字符（含 \u）
                        try:
                            out.append(chr(int(uni[2:], 16)))
                        except ValueError:
                            out.append(uni)
                        uni = ""
                    continue
                if esc:
                    mapping = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
                    if ch == "u":
                        uni = "\\u"
                    else:
                        out.append(mapping.get(ch, ch))
                    esc = False
                    continue
                if ch == "\\":
                    esc = True
                    continue
                if ch == '"':
                    state = "done"
                    return
                out.append(ch)

        def flush() -> str:
            nonlocal out
            text = "".join(out)
            out = []
            return text

        return feed, flush

    @staticmethod
    def _stream_content(chunk: Any) -> str:
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            return ""
        delta = getattr(choices[0], "delta", None)
        if delta is None and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
        content = getattr(delta, "content", None) if delta is not None else None
        if content is None and isinstance(delta, dict):
            content = delta.get("content")
        return str(content) if content else ""

    def stream_answer(self, question: str, records: list[dict[str, Any]], history: list[dict[str, str]] | None = None) -> Iterable[dict[str, Any]]:
        """流式调用 DeepSeek，同时只把 JSON answer 字段增量发送给前端。"""

        raw = ""
        try:
            feed, flush = self._answer_stream_decoder()
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                response_format={"type": "json_object"},
                stream=True,
                messages=self._messages(question, records, history),
            )
            for chunk in response:
                piece = self._stream_content(chunk)
                if not piece:
                    continue
                raw += piece
                feed(piece)
                delta = flush()
                if delta:
                    yield {"type": "delta", "text": delta}
            if not raw.strip():
                raise RAGError("DeepSeek 返回了空回答")
            yield {"type": "result", "result": self._parse_json_response(raw)}
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"调用 DeepSeek 流式回答接口失败：{exc}") from exc


class IncrementalBM25:
    """支持增量追加的轻量 BM25，避免每导入一篇都全量重建。

    postings: token -> {doc_index: term_frequency}
    查询时只遍历查询词对应的倒排链，不再重算全量语料。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = {}
        self.doc_lens: list[int] = []
        self.total_len = 0

    def add(self, tokens: list[str]) -> None:
        doc_id = len(self.doc_lens)
        self.doc_lens.append(len(tokens))
        self.total_len += len(tokens)
        if not tokens:
            return
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token, tf in counts.items():
            postings = self.postings.get(token)
            if postings is None:
                self.postings[token] = {doc_id: tf}
            else:
                postings[doc_id] = tf

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        doc_count = len(self.doc_lens)
        if doc_count == 0:
            return []
        avgdl = self.total_len / doc_count if self.total_len else 1.0
        scores = [0.0] * doc_count
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            for doc_id, tf in postings.items():
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                if denom:
                    scores[doc_id] += idf * tf * (self.k1 + 1) / denom
        return scores

    def overlap(self, query_tokens: set[str]) -> dict[int, float]:
        """查询词在每篇文档中的覆盖率（命中词数 / 查询词数）。"""

        if not query_tokens:
            return {}
        counts: dict[int, int] = {}
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            for doc_id in postings:
                counts[doc_id] = counts.get(doc_id, 0) + 1
        inv = 1.0 / len(query_tokens)
        return {doc_id: count * inv for doc_id, count in counts.items()}


class KnowledgeBase:
    """Chroma 向量库 + BM25 内存索引。"""

    def __init__(self, embedding_service: EmbeddingService) -> None:
        try:
            import chromadb
        except Exception as exc:  # pragma: no cover - 依赖安装问题
            raise ConfigError(f"初始化 ChromaDB 失败，请先安装依赖：{exc}") from exc

        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.embedding_service = embedding_service
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        # rag_demo 存实际向量，余弦空间适合 bge-m3 的语义相似度。
        self.chunk_collection = self.client.get_or_create_collection(
            name="rag_demo",
            metadata={"hnsw:space": "cosine"},
        )
        # full_docs 只用于查看原文。写入时显式传一维占位向量，避免 Chroma
        # 尝试下载默认 all-MiniLM-L6-v2 模型。
        try:
            self.full_collection = self.client.get_or_create_collection(
                name="full_docs",
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except TypeError:  # 兼容较旧版本 Chroma 的参数签名
            self.full_collection = self.client.get_or_create_collection(
                name="full_docs",
                metadata={"hnsw:space": "cosine"},
            )
        self.bm25: Any | None = None
        self.records: list[ChunkRecord] = []
        self.record_by_id: dict[str, ChunkRecord] = {}
        self._rebuild_bm25()

    @staticmethod
    def _chunk_id(source: str, index: int) -> str:
        digest = hashlib.sha1(f"{source}:{index}".encode("utf-8")).hexdigest()[:20]
        return f"chunk_{digest}"

    def _load_chunk_records(self) -> list[ChunkRecord]:
        data = self.chunk_collection.get(include=["documents", "metadatas"])
        ids = data.get("ids", [])
        documents = data.get("documents", []) or []
        metadatas = data.get("metadatas", []) or []
        records: list[ChunkRecord] = []
        for index, chunk_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            content = documents[index] if index < len(documents) else ""
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    source=str(metadata.get("source", "未知文件")),
                    content=content,
                    chunk_index=int(metadata.get("chunk_index", index)),
                    total_chunks=int(metadata.get("total_chunks", 1)),
                )
            )
        return records

    def _rebuild_bm25(self) -> None:
        """启动、删除或覆盖同名文件后从 Chroma 全量重建内存索引。"""

        with self._lock:
            self.records = self._load_chunk_records()
            self.record_by_id = {record.chunk_id: record for record in self.records}
            bm25 = IncrementalBM25()
            for record in self.records:
                bm25.add(tokenize(record.content))
            self.bm25 = bm25 if self.records else None

    def upsert_document(self, source: str, text: str) -> int:
        """解析后的完整原文切块、向量化并写入两个集合。"""

        chunks = split_text(text)
        if not chunks:
            raise RAGError(f"{source} 没有可入库的文字")
        vectors = self.embedding_service.embed(chunks)
        if len(vectors) != len(chunks):
            raise RAGError(f"{source} 的向量数量不正确")
        # 分词放在锁外，避免长耗时占用知识库锁（健康检查和检索会被阻塞）。
        token_lists = [tokenize(chunk) for chunk in chunks]

        with self._lock:
            had_source = any(record.source == source for record in self.records)
            # 同名文件按覆盖处理，避免重复文件在问答时混淆。
            self.delete_document(source, rebuild=False)
            uploaded_at = now_iso()
            ids = [self._chunk_id(source, index) for index in range(len(chunks))]
            metadatas = [
                {
                    "source": source,
                    "chunk_index": index,
                    "total_chunks": len(chunks),
                    "uploaded_at": uploaded_at,
                }
                for index in range(len(chunks))
            ]
            self.chunk_collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=vectors,
                metadatas=metadatas,
            )
            # 传占位向量，彻底绕过 full_docs collection 的默认 embedding function。
            self.full_collection.upsert(
                ids=[source],
                documents=[text],
                embeddings=[[0.0]],
                metadatas=[
                    {
                        "source": source,
                        "chunk_count": len(chunks),
                        "uploaded_at": uploaded_at,
                    }
                ],
            )
            if had_source:
                # 覆盖同名文件：旧片段已被删除，全量重载最稳妥（仅同名覆盖时走这里）。
                self._rebuild_bm25()
            else:
                # 增量更新内存索引：只对新增片段分词并追加倒排表，
                # 不再每篇文档都全量重建 BM25（免费实例 0.1 CPU 扛不住 O(N²)）。
                if self.bm25 is None:
                    self.bm25 = IncrementalBM25()
                for index, chunk in enumerate(chunks):
                    record = ChunkRecord(
                        chunk_id=ids[index],
                        source=source,
                        content=chunk,
                        chunk_index=index,
                        total_chunks=len(chunks),
                    )
                    self.records.append(record)
                    self.record_by_id[record.chunk_id] = record
                    self.bm25.add(token_lists[index])
        return len(chunks)

    def delete_document(self, source: str, rebuild: bool = True) -> None:
        with self._lock:
            self.chunk_collection.delete(where={"source": source})
            try:
                self.full_collection.delete(ids=[source])
            except Exception:
                # 某些旧版 Chroma 在不存在 id 时会抛异常，删除本身仍然是幂等的。
                logger.debug("原文集合中没有文件 %s", source)
            if rebuild:
                self._rebuild_bm25()

    def delete_documents(self, sources: list[str]) -> int:
        for source in sources:
            self.delete_document(source, rebuild=False)
        self._rebuild_bm25()
        return len(sources)

    def clear(self) -> None:
        with self._lock:
            # ChromaDB 要求 where 至少包含一个操作符，不能直接传空字典。
            # 先取出全部 id，再按 id 删除，兼容不同版本的 Chroma API。
            chunk_ids = self.chunk_collection.get().get("ids", [])
            full_ids = self.full_collection.get().get("ids", [])
            if chunk_ids:
                self.chunk_collection.delete(ids=chunk_ids)
            if full_ids:
                self.full_collection.delete(ids=full_ids)
            self._rebuild_bm25()

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            data = self.full_collection.get(include=["metadatas"])
            ids = data.get("ids", [])
            metadatas = data.get("metadatas", []) or []
            documents: list[dict[str, Any]] = []
            for index, source in enumerate(ids):
                metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
                documents.append(
                    {
                        "source": source,
                        "chunk_count": int(metadata.get("chunk_count", 0)),
                        "uploaded_at": metadata.get("uploaded_at"),
                    }
                )
            return sorted(documents, key=lambda item: item["source"].lower())

    def get_document(self, source: str) -> dict[str, Any] | None:
        with self._lock:
            data = self.full_collection.get(ids=[source], include=["documents", "metadatas"])
            ids = data.get("ids", [])
            if not ids:
                return None
            documents = data.get("documents", []) or []
            metadatas = data.get("metadatas", []) or []
            return {
                "source": source,
                "content": documents[0] if documents else "",
                "metadata": metadatas[0] if metadatas else {},
            }

    def _vector_candidates(
        self,
        question: str,
        candidate_k: int,
        record_count: int,
    ) -> list[tuple[str, int, float]]:
        if record_count <= 0:
            return []
        vector = self.embedding_service.embed([question])[0]
        result = self.chunk_collection.query(
            query_embeddings=[vector],
            n_results=min(candidate_k, record_count),
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0] or []
        candidates: list[tuple[str, int, float]] = []
        for rank, chunk_id in enumerate(ids, start=1):
            distance_index = rank - 1
            distance = distances[distance_index] if distance_index < len(distances) else None
            # Chroma cosine distance = 1 - cosine similarity。将结果限制到 [0, 1]
            # 便于通过 MIN_RELEVANCE_SCORE 进行可解释的阈值判断。
            similarity = 0.0 if distance is None else max(0.0, min(1.0, 1.0 - float(distance)))
            candidates.append((chunk_id, rank, similarity))
        return candidates

    @staticmethod
    def _bm25_candidates(
        question: str,
        candidate_k: int,
        bm25: Any | None,
        records: tuple[ChunkRecord, ...],
    ) -> list[tuple[str, int, float]]:
        if bm25 is None or not records:
            return []
        scores = bm25.get_scores(tokenize(question))
        ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        max_score = max((max(float(score), 0.0) for score in scores), default=0.0)
        return [
            (
                records[index].chunk_id,
                rank,
                max(0.0, float(scores[index])) / max_score if max_score else 0.0,
            )
            for rank, index in enumerate(ranked_indexes[:candidate_k], start=1)
        ]

    @staticmethod
    def _lexical_overlap(
        question: str,
        records: tuple[ChunkRecord, ...],
        bm25: Any | None = None,
    ) -> dict[str, float]:
        """计算查询词与片段的覆盖率，作为确定性重排序信号。"""

        query_tokens = set(tokenize(question))
        if not query_tokens:
            return {record.chunk_id: 0.0 for record in records}
        if bm25 is not None and hasattr(bm25, "overlap"):
            # 直接查倒排索引，避免每次查询都重新 tokenize 全部片段（O(N) → O(命中)）。
            overlaps = bm25.overlap(query_tokens)
            return {
                record.chunk_id: round(overlaps.get(index, 0.0), 6)
                for index, record in enumerate(records)
            }
        return {
            record.chunk_id: round(
                len(query_tokens.intersection(set(tokenize(record.content)))) / len(query_tokens),
                6,
            )
            for record in records
        }

    def retrieve(self, question: str, top_k: int = 4) -> list[dict[str, Any]]:
        """向量检索和 BM25 各取候选，进行加权 RRF 和确定性重排序。

        只在这里复制内存索引快照。embedding 网络调用和 Chroma 查询都在锁外执行，
        避免一个慢请求阻塞其他问答请求。软阈值只用于判断是否整体拒答，
        不会把 top_k 中低于阈值的真实候选直接删掉。
        """

        with self._lock:
            if not self.records:
                return []
            records = tuple(self.records)
            record_by_id = dict(self.record_by_id)
            bm25 = self.bm25

        candidate_k = min(max(top_k * 3, 8), len(records))
        vector_candidates = self._vector_candidates(question, candidate_k, len(records))
        keyword_candidates = self._bm25_candidates(question, candidate_k, bm25, records)
        rrf_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}
        keyword_scores: dict[str, float] = {}
        exact_query = is_exact_query(question)
        bm25_weight = BM25_WEIGHT * (EXACT_BM25_MULTIPLIER if exact_query else 1.0)
        for chunk_id, rank, similarity in vector_candidates:
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + VECTOR_WEIGHT / (RRF_K + rank)
            vector_scores[chunk_id] = similarity
        for chunk_id, rank, similarity in keyword_candidates:
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + bm25_weight / (RRF_K + rank)
            keyword_scores[chunk_id] = similarity

        if not rrf_scores:
            return []
        lexical_scores = self._lexical_overlap(question, records, bm25)
        max_rrf = max(rrf_scores.values(), default=0.0)
        rerank_scores: dict[str, float] = {}
        for chunk_id in rrf_scores:
            normalized_rrf = rrf_scores[chunk_id] / max_rrf if max_rrf else 0.0
            semantic_score = vector_scores.get(chunk_id, 0.0)
            keyword_score = keyword_scores.get(chunk_id, 0.0)
            lexical_score = lexical_scores.get(chunk_id, 0.0)
            score = (
                0.50 * normalized_rrf
                + 0.25 * semantic_score
                + 0.15 * keyword_score
                + 0.10 * lexical_score
            )
            if exact_query:
                score += 0.10 * max(keyword_score, lexical_score)
            rerank_scores[chunk_id] = min(1.0, score)

        ranked_ids = sorted(
            rrf_scores,
            key=lambda item: (rerank_scores[item], rrf_scores[item]),
            reverse=True,
        )[:top_k]

        # 拒答判断只用"绝对相关性"信号：向量余弦相似度 与 词面覆盖率 的较大值。
        # 不能用 BM25 的 score/max_score 相对归一化（最高分恒为 1.0），否则拒答失效。
        def absolute_relevance(chunk_id: str) -> float:
            return max(vector_scores.get(chunk_id, 0.0), lexical_scores.get(chunk_id, 0.0))

        if not ranked_ids or max(absolute_relevance(chunk_id) for chunk_id in ranked_ids) < MIN_RELEVANCE_SCORE:
            return []
        return [
            {
                "chunk_id": chunk_id,
                "source": record_by_id[chunk_id].source,
                "content": record_by_id[chunk_id].content,
                "chunk_index": record_by_id[chunk_id].chunk_index,
                "score": round(rrf_scores[chunk_id], 6),
                "rrf_score": round(rrf_scores[chunk_id], 6),
                "relevance_score": round(absolute_relevance(chunk_id), 6),
                "rerank_score": round(rerank_scores[chunk_id], 6),
                "bm25_weight": round(bm25_weight, 4),
                "exact_query": exact_query,
            }
            for chunk_id in ranked_ids
            if chunk_id in record_by_id
        ]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """按 chunk_id 回查当前索引中的真实原文和来源。"""

        with self._lock:
            record = self.record_by_id.get(chunk_id)
            if record is None:
                return None
            return {
                "chunk_id": record.chunk_id,
                "source": record.source,
                "content": record.content,
                "chunk_index": record.chunk_index,
                "total_chunks": record.total_chunks,
            }


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=8)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=12)


class DeleteRequest(BaseModel):
    sources: list[str] = Field(min_length=1, max_length=100)


embedding_service = EmbeddingService()
answer_service = AnswerService()
knowledge_base: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    if knowledge_base is None:
        raise HTTPException(status_code=503, detail="知识库尚未初始化，请稍后重试")
    return knowledge_base


def _auto_import_samples(kb: KnowledgeBase) -> None:
    """后台线程：把 sample_docs 中的文档导入知识库（小文件优先，失败重试）。"""

    try:
        existing = {item["source"] for item in kb.list_documents()}
        paths = [
            path
            for path in SAMPLE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        # 小文件（说明文档）先导入，知识库尽快可用；大体积 PDF 慢慢补齐。
        for sample_path in sorted(paths, key=lambda item: item.stat().st_size):
            if sample_path.name in existing:
                continue
            for attempt in range(1, 4):
                try:
                    sample_text = extract_text(sample_path.name, sample_path.read_bytes())
                    count = kb.upsert_document(sample_path.name, sample_text)
                    logger.info("已自动导入示例文档 %s，共 %s 个片段", sample_path.name, count)
                    break
                except Exception as exc:
                    logger.warning(
                        "示例文档 %s 自动入库失败（第 %s 次）：%s",
                        sample_path.name,
                        attempt,
                        exc,
                    )
                    if attempt == 3:
                        logger.error("示例文档 %s 最终导入失败，已跳过", sample_path.name)
                    else:
                        time.sleep(3)
    except Exception:
        logger.exception("sample_docs 后台导入异常")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """启动时加载索引，后台线程导入 sample_docs（不阻塞端口启动）。

    大 PDF（论文）导入要几分钟，同步阻塞会让 Render 等端口超时；
    放到后台线程后端口立刻可用，文档按体积从小到大逐渐补齐。
    """

    global knowledge_base
    try:
        knowledge_base = KnowledgeBase(embedding_service)
    except Exception:
        knowledge_base = None
        logger.exception("知识库初始化失败")
    else:
        threading.Thread(
            target=_auto_import_samples,
            args=(knowledge_base,),
            name="sample-docs-import",
            daemon=True,
        ).start()
    yield


app = FastAPI(title="RAG 知识库问答 Demo", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    kb = get_knowledge_base()
    # 不走知识库锁：导入期间健康检查要始终保持响应，否则 Render 会判定实例不健康并重启。
    document_ids = kb.full_collection.get(include=[]).get("ids", [])
    return {"status": "ok", "documents": len(document_ids), "chunks": len(kb.records)}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    kb = get_knowledge_base()
    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一个文件")

    succeeded: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for upload_file in files:
        source = Path(upload_file.filename or "").name
        if not source:
            errors.append({"source": "未知文件", "error": "文件名为空"})
            continue
        try:
            data = await upload_file.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise RAGError(f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024} MB 限制")
            text = extract_text(source, data)
            chunks = kb.upsert_document(source, text)
            succeeded.append({"source": source, "chunk_count": chunks})
        except RAGError as exc:
            errors.append({"source": source, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - 兜底日志
            logger.exception("文件 %s 入库失败", source)
            errors.append({"source": source, "error": f"入库失败：{exc}"})
    return {"message": "上传处理完成", "files": succeeded, "errors": errors}


def build_retrieved_chunks(retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": record["chunk_id"],
            "source": record["source"],
            "content": record["content"],
            "chunk_index": record["chunk_index"],
            "score": record["score"],
            "rrf_score": record.get("rrf_score", record["score"]),
            "relevance_score": record.get("relevance_score", 0.0),
            "rerank_score": record.get("rerank_score", record.get("score", 0.0)),
            "bm25_weight": record.get("bm25_weight"),
            "exact_query": record.get("exact_query", False),
        }
        for rank, record in enumerate(retrieved, start=1)
    ]


def finalize_answer_payload(
    kb: KnowledgeBase,
    retrieved: list[dict[str, Any]],
    model_result: dict[str, Any],
) -> dict[str, Any]:
    """校验模型引用，只返回检索结果中真实存在的 chunk。"""

    retrieved_chunks = build_retrieved_chunks(retrieved)
    retrieved_by_id = {record["chunk_id"]: record for record in retrieved}
    valid_citations: list[str] = []
    cited_sources: list[dict[str, Any]] = []
    for chunk_id in model_result.get("citations", []):
        if chunk_id in valid_citations or chunk_id not in retrieved_by_id:
            continue
        record = kb.get_chunk(chunk_id)
        if record is None:
            continue
        ranked_record = retrieved_by_id[chunk_id]
        valid_citations.append(chunk_id)
        cited_sources.append(
            {
                "index": len(valid_citations),
                "chunk_id": record["chunk_id"],
                "source": record["source"],
                "content": record["content"],
                "chunk_index": record["chunk_index"],
                "score": ranked_record["score"],
                "rrf_score": ranked_record.get("rrf_score", ranked_record["score"]),
                "relevance_score": ranked_record.get("relevance_score", 0.0),
                "rerank_score": ranked_record.get("rerank_score", ranked_record["score"]),
            }
        )

    answer = str(model_result.get("answer", "")).strip()
    # 没有任何真实引用时不返回无依据的自由回答，避免模型自造或引用无效 chunk_id。
    if answer == AnswerService.REFUSAL_ANSWER or not valid_citations:
        answer = AnswerService.REFUSAL_ANSWER
        valid_citations = []
        cited_sources = []
    return {
        "answer": answer,
        "citations": valid_citations,
        "sources": cited_sources,
        "retrieved_chunks": retrieved_chunks,
        "retrieved_count": len(retrieved_chunks),
    }


def refusal_payload() -> dict[str, Any]:
    return {
        "answer": AnswerService.REFUSAL_ANSWER,
        "citations": [],
        "sources": [],
        "retrieved_chunks": [],
        "retrieved_count": 0,
    }


def sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/ask")
async def ask(request: AskRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    kb = get_knowledge_base()
    try:
        retrieved = kb.retrieve(question, request.top_k)
        if not retrieved:
            return refusal_payload()
        model_result = answer_service.answer(question, retrieved, request.history)
        return finalize_answer_payload(kb, retrieved, model_result)
    except (RAGError, ConfigError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - 兼容向量库底层异常
        logger.exception("问答检索失败")
        raise HTTPException(status_code=502, detail=f"检索服务暂时不可用：{exc}") from exc


@app.post("/api/ask/stream")
async def ask_stream(request: AskRequest) -> StreamingResponse:
    """以 SSE 增量输出回答，结束事件仍包含经过校验的完整引用。"""

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    kb = get_knowledge_base()
    try:
        retrieved = kb.retrieve(question, request.top_k)
    except (RAGError, ConfigError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - 兼容向量库底层异常
        logger.exception("流式问答检索失败")
        raise HTTPException(status_code=502, detail=f"检索服务暂时不可用：{exc}") from exc

    if not retrieved:
        return StreamingResponse(
            iter([sse_event("done", refusal_payload())]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def event_generator() -> Iterable[str]:
        try:
            yield sse_event("status", {"stage": "retrieved", "retrieved_count": len(retrieved)})
            model_result: dict[str, Any] | None = None
            for item in answer_service.stream_answer(question, retrieved, request.history):
                if item.get("type") == "delta":
                    yield sse_event("delta", {"text": item.get("text", "")})
                elif item.get("type") == "result":
                    model_result = item.get("result")
            if model_result is None:
                raise RAGError("DeepSeek 没有返回结构化回答")
            yield sse_event("done", finalize_answer_payload(kb, retrieved, model_result))
        except (RAGError, ConfigError) as exc:
            yield sse_event("error", {"detail": str(exc)})
        except Exception as exc:  # pragma: no cover - 流式连接中的兜底错误
            logger.exception("流式回答失败")
            yield sse_event("error", {"detail": f"回答服务暂时不可用：{exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/docs")
async def list_docs() -> dict[str, Any]:
    return {"documents": get_knowledge_base().list_documents()}


@app.get("/api/docs/{source}")
async def get_doc(source: str) -> dict[str, Any]:
    document = get_knowledge_base().get_document(source)
    if document is None:
        raise HTTPException(status_code=404, detail="文件不存在")
    return document


@app.post("/api/docs/delete")
async def delete_docs(request: DeleteRequest) -> dict[str, Any]:
    sources = [Path(source).name for source in request.sources if Path(source).name]
    if not sources:
        raise HTTPException(status_code=400, detail="没有有效的文件名")
    deleted = get_knowledge_base().delete_documents(sources)
    return {"message": f"已删除 {deleted} 个文件", "deleted": sources}


@app.delete("/api/docs")
async def clear_docs() -> dict[str, str]:
    get_knowledge_base().clear()
    return {"message": "知识库已清空"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")), reload=True)
