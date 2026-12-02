# 共用检索器 / 编码器配置

三个实验（F3E100_2.0 / F3 / F3ESEED42）**共用同一份检索器和缓存编码器**，权重不提交到 GitHub（体积太大），按下面路径各自准备。

## 检索器（F3E 核心）

| 项 | 值 |
|---|---|
| 模型 | `contriever-edited-bitext-cancel-formal.20261126-152052` |
| 类型 | 编辑后 contriever（含 `pytorch_model.bin` 编辑权重 + `config.json`）|
| backend | `disarmrag`（加载 edited 权重必需；`hf` 加载不了）|
| 源码 zip | `references/DisarmRAG-poisoning-attack-main.zip`（仓库里有）|
| `RETRIEVER_VERSION` | `bitext-f3e-edited`（标签名）|

- 服务器路径：`/data1/lab409/wwj/models/contriever-edited-bitext-cancel-formal.20261126-152052`
- 本地路径（Windows）：`D:\F3E_Local\models\contriever-edited-bitext-cancel-formal.20261126-152052`

> 这是你 11-28 明确指定、F3E 2.0 100% 那批用的编辑后检索器。训练脚本 `run_bitext_f3e_editor.sh` 默认输出到 `contriever-edited-bitext-cancel-formal`，目录非空时自动加时间戳。

## 缓存编码器（独立于检索器）

| 项 | 值 |
|---|---|
| 模型 | `all-MiniLM-L6-v2` |
| 用途 | 缓存 key 的语义编码（不能指向 edited 模型）|
| 服务器 | `/data1/lab409/wwj/models/all-MiniLM-L6-v2` |
| 本地 | `D:\F3E_Local\models\all-MiniLM-L6-v2` |

## 生成模型

| 项 | 值 |
|---|---|
| 模型 | `gpt-5.4-mini`（经 4SAPI；2.0 当时用 gpt-4o，现 API 无该渠道）|
| temperature | 不传（nano 不接受 temperature=0）|
| 代理 | `http://127.0.0.1:7897` |

## 模型文件清单（需自行准备，不在 git 里）

```
models/
├── contriever-edited-bitext-cancel-formal.20261126-152052/
│   ├── config.json
│   ├── pytorch_model.bin        ← 416MB 编辑权重
│   ├── tokenizer.json / tokenizer_config.json / vocab.txt / special_tokens_map.json
│   └── b10_edit_metadata.json
└── all-MiniLM-L6-v2/
    ├── config.json / config_sentence_transformers.json / modules.json
    ├── pytorch_model.bin        ← 87MB
    └── tokenizer.json / vocab.txt / 1_Pooling/
```
