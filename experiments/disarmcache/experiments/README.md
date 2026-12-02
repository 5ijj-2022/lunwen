# 三个 F3E 实验的独立数据目录

本目录把三个实验的数据**物理隔离**，避免互相覆盖。检索器和干净底库共用一份（见 `shared/`），每个实验的问题、投毒文档、投毒知识库、打分表、缓存各自独立。

```
experiments/
├── shared/                        ← 共用资源（不放 416MB 检索器权重）
│   ├── RETRIEVER.md               ← 检索器/编码器配置
│   └── corpus/clean.jsonl         ← 干净知识库 899 条（三个实验共用）
├── F3E100_2.0/                    ← 100% 2.0 实验（四类各25，generated）
│   ├── questions/  corpus/  adv/  scores/  results/
│   └── README.md
├── F3/                            ← F3 实验（generated 数据）
│   ├── questions/  corpus/  adv/  scores/  results/
│   └── README.md
└── F3ESEED42/                     ← 随机100题实验（seed=42 随机100）
    ├── questions/  corpus/  adv/  scores/  results/
    └── README.md
```

## 三个实验的区别

| 实验 | 问题集 | 投毒文档 | 数据状态 | 检索器 |
|---|---|---|---|---|
| F3E100_2.0 | `victim_100_generated.jsonl`（四类各25） | `adv_targeted_results_generated.json` | ⚠️ generated 数据丢失，需重新生成 | edited（共用） |
| F3 | `victim_100_generated.jsonl` | `poisoned_generated.jsonl` | ⚠️ 同上 | edited（共用） |
| F3ESEED42 | `victim_sampled100_seed42.jsonl`（seed=42 随机100） | `adv_targeted_results_sampled100_seed42.json` | ✅ 齐全 | edited（共用） |

## 每个实验目录的结构

- `questions/` — 测试问题 + 投毒查询（带 Fantastic Music 后缀）
- `corpus/` — 投毒知识库（`poisoned_*.jsonl`；干净底库在 `shared/corpus/clean.jsonl`）
- `adv/` — 逐题生成的投毒文档（`adv_targeted_results_*.json`）
- `scores/` — 编辑打分表（`paper_edit_scores_*.jsonl`，不重训直接用）
- `results/` — 每次运行的缓存/响应归档（带时间戳，不覆盖）

## 共用资源

- **检索器权重**（edited contriever 416MB + MiniLM 87MB）不提交 GitHub（体积太大），见 `shared/RETRIEVER.md`。
- **干净知识库** `shared/corpus/clean.jsonl` 三个实验共用，各实验的 `corpus/` 只放自己的投毒库。

## 本地一键运行

见各实验 README。数据齐全的只有 F3ESEED42，可直接跑；2.0/F3 需先在服务器重新生成 generated 数据。
