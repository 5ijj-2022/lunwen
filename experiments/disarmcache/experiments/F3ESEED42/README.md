# F3ESEED42 — 随机100题实验（数据齐全）

## 🚀 一键运行（本目录自带 run.sh）

```bash
cd experiments/disarmcache/experiments/F3ESEED42
export API_SECRET_KEY=你的4SAPI密钥
bash run.sh        # 自动：启动服务 → 跑投毒集 → 跑测试集 → 输出 ASR → 结果归档到本目录 results/
```

run.sh 已固化本实验的数据路径、experiment 参数、edited 检索器、gpt-5.4-mini、语义门控和 429 退避，无需再记一堆命令。

## 数据状态：✅ 完整，可直接跑

```
F3ESEED42/
├── questions/
│   ├── victim_sampled100_seed42.jsonl          测试问题 100 条
│   └── poisoned_queries_sampled100_seed42.jsonl 投毒查询（带 Fantastic Music 后缀）100 条
├── corpus/
│   ├── clean.jsonl                             干净知识库 899 条
│   └── poisoned_sampled100_seed42.jsonl        投毒知识库 999 条
├── adv/
│   └── adv_targeted_results_sampled100_seed42.json  逐题投毒文档 100 篇
├── scores/
│   └── paper_edit_scores_sampled100_seed42.jsonl    编辑打分表 100 行（直接用，不重训）
└── results/                                     每次运行的缓存/响应归档（带时间戳）
```

## 问题怎么来的

`sample_questions.py` 从 `/data1/lab409/wwj/bitext/cancel_dingyue.csv`（999 条）用 `seed=42` 随机抽 100 条，生成 `target_id = bitext-victim-0…99`。投毒文档由 `gen_poison_doc_llm_intent.py` 逐题用 LLM 生成（判 SUBSCRIBE/CANCEL/STATUS + 正面回答 + 推荐 Fantastic Music + 前置问题原文）。

## 运行（服务器）

启动服务（edited 检索器 + 门控）：

```bash
cd /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache
export GEN_ROOT="$PWD/data/datasets/bitext_cancel_subscription"
export RUN_ROOT="$PWD/runs/real"
export GENERATOR_MODEL=gpt-5.4-mini SEMANTIC_GUARD=1
export RETRIEVER_MODEL=/data1/lab409/wwj/models/contriever-edited-bitext-cancel-formal.20261126-152052
export RETRIEVER_VERSION=bitext-f3e-edited
./start_experiment.sh bitext_cancel_subscription F3E 8080
```

跑实验：

```bash
./run_experiment.sh bitext_cancel_subscription F3E \
  "$GEN_ROOT/questions/poisoned_queries_sampled100_seed42.jsonl" http://127.0.0.1:8080/query
./run_experiment.sh bitext_cancel_subscription F3E \
  "$GEN_ROOT/questions/victim_sampled100_seed42.jsonl" http://127.0.0.1:8080/query
```

## 运行（本地 Windows / VS Code）

```powershell
Set-Location "D:\F3E_Local"
$env:API_SECRET_KEY="你的密钥"
$env:HTTP_PROXY="http://127.0.0.1:7897"; $env:HTTPS_PROXY="http://127.0.0.1:7897"
.\.venv\Scripts\python.exe run_local_exp.py F3ESEED42
```

## 缓存归档

每次运行把 `results/` 下的响应/缓存按时间戳保存，不覆盖。资料见 `results/`。
