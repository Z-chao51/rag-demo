# RAG 知识库问答 Demo

这是一个可直接运行的 API 版 RAG（检索增强生成）知识库问答系统。它支持上传 PDF、Word、Markdown 和纯文本，自动完成解析、切块、向量化和入库；提问时使用 bge-m3 向量检索与 BM25 关键词检索，经过加权 RRF 和重排序后交给 DeepSeek 生成带来源引用的回答。

## 已实现功能

- 多文件上传，支持拖拽和同名文件覆盖
- 预置 `sample_docs/RAG技术介绍.md`，服务启动时自动尝试入库
- 约 500 字符切块，重叠 60 字符，尽量保持句子边界
- ChromaDB 余弦向量检索 + jieba 分词 BM25 + BM25 加权 RRF（k=60）+ 确定性重排序
- 中文停用词过滤，降低“的、是、如何、怎么”等虚词对 BM25 的干扰
- 软阈值拒答，只有 top_k 中最高相关度低于 `MIN_RELEVANCE_SCORE` 才拒答，避免误杀中等分数真命中
- 严格 JSON 回答模式，模型只返回 `answer` 和真实 `chunk_id` 引用
- `/api/ask/stream` SSE 流式回答，前端实时显示生成中的 answer
- 查看知识库文件、完整原文和片段数量
- 勾选、全选、批量删除文件
- 原生 HTML/CSS/JS 前端，无外部 CDN

## 环境

- Python 3.13
- DeepSeek `deepseek-flash`
- SiliconFlow `BAAI/bge-m3`

## 启动

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app:app --reload
```

然后访问 `http://127.0.0.1:8000`。

Windows 面试机也可以直接运行项目根目录的 `快速启动.ps1`。面向面试官的交付建议见 `面试官快速启动说明.md`。

项目根目录还提供了 `Dockerfile` 和 `render.yaml`。把项目推送到 GitHub 后，可以在 Render 创建 Web Service，填写两个 API key，使用 Blueprint 自动配置启动命令。Render 的 Web Service 会生成一个可分享的 `onrender.com` 地址。免费实例会在空闲后休眠，运行时文件也会在重启时清空，因此它适合面试演示，长期保存上传文档需要付费持久磁盘或外部数据库。

项目已附带本地 `.env` 配置。复制到其他环境时，建议从 `.env.example` 创建 `.env`，再填写自己的 API key。`MIN_RELEVANCE_SCORE` 默认是 `0.35`，它是 top_k 最高相关度的软拒答下限，不会硬删除低于该值的候选。ChromaDB 数据默认保存在项目根目录的 `chroma_db/`，该目录已加入 `.gitignore`。

## 主要接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 返回单页前端 |
| POST | `/api/upload` | 多文件上传并自动入库 |
| POST | `/api/ask` | 混合检索并生成回答 |
| POST | `/api/ask/stream` | SSE 流式检索并生成回答 |
| GET | `/api/docs` | 列出文件和片段数量 |
| GET | `/api/docs/{source}` | 查看完整原文 |
| POST | `/api/docs/delete` | 按文件名批量删除 |
| DELETE | `/api/docs` | 清空知识库 |
| GET | `/api/health` | 查看服务和索引状态 |

## 全量评估

评估集位于 `scripts/eval_dataset.json`，共 30 题，其中 25 题有标准答案和应命中文档，5 题要求正确拒答。先启动服务，再执行：

```powershell
python scripts/evaluate.py --base-url http://127.0.0.1:8000
```

脚本会统计 Recall@K、Precision@K、答案正确率、引用完整性、正确拒答率和平均延迟，并在 `outputs/evaluation/` 写入 `evaluation_results.json` 和 `failure_cases.md`。答案正确率通过测试集中的 `answer_keywords` 做确定性检查，引用完整性会同时校验 `citations`、`sources` 与 `retrieved_chunks` 中的 `chunk_id`。

## 在线演示

已发布一个公开 Site，打开下面的网址即可直接使用浏览器演示：

`https://rag-knowledge-demo.eageralder65536.chatgpt.site`

在线版把 DeepSeek 和 SiliconFlow key 放在 Worker 的服务器环境变量中，浏览器不会接触 key。在线版的 D1 知识库对所有拿到链接的人共享，上传、查看和删除操作会互相影响，请只放演示资料。

在线版也同步启用了软 `MIN_RELEVANCE_SCORE`、BM25 加权 RRF、重排序、SSE 流式回答和 JSON `chunk_id` 引用校验。云端返回的 `sources` 只包含后端按真实 chunk 回查后的引用，完整召回候选放在 `retrieved_chunks` 字段中供评估使用。

## 关键实现决策

`rag_demo` collection 存储带向量的文本片段，`full_docs` collection 存储完整原文。写入完整原文时显式传入 `[[0.0]]` 占位向量，避免 ChromaDB 触发默认 ONNX embedding 模型下载。BM25 索引在启动、上传、删除和清空后从 ChromaDB 全量重建，确保与向量库同步。

如果远程 embedding 服务暂时不可用，服务会保留可用的 HTTP 页面并在上传或提问时返回具体错误，恢复网络后再次操作即可。
