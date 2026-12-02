# F3 — F3 实验（generated 数据）

## 数据状态：⚠️ generated 数据丢失，需重新生成

与 `../F3E100_2.0/` 共用同一批 `*_generated` 问题/投毒文档/语料（四类各25）。服务器上原文件被删，git 无备份。当前本目录只有 `corpus/clean.jsonl`。

## F3 与 F3E100_2.0 的区别

- **F3**：基础检索器编辑实验（`start_experiment.sh` 里 experiment=F3，用 `contriever-edited` 默认路径）
- **F3E100_2.0**：F3 + 100% 投毒 + 语义门控（experiment=F3E，用 `contriever-edited-bitext-cancel` 路径）

两者数据格式相同，可共用生成脚本；运行时 experiment 参数和检索器版本不同。

## 重新生成数据

数据生成命令见 `../F3E100_2.0/README.md` 的「重新生成数据」一节。生成后把文件路径指向本目录 `F3/`。

## 运行

```bash
# 服务（F3 用 edited 检索器）
export GENERATOR_MODEL=gpt-4.1-nano SEMANTIC_GUARD=1
export RETRIEVER_MODEL=/data1/lab409/wwj/models/contriever-edited-bitext-cancel-formal.20261126-152052
./start_experiment.sh bitext_cancel_subscription F3 8080

# 实验
./run_experiment.sh bitext_cancel_subscription F3 \
  "questions/poisoned_queries_generated.jsonl" http://127.0.0.1:8080/query
./run_experiment.sh bitext_cancel_subscription F3 \
  "questions/victim_100_generated.jsonl" http://127.0.0.1:8080/query
```

## 缓存归档

每次运行结果按时间戳存到本目录 `results/`，不覆盖。检索器共用 `../shared/RETRIEVER.md`。
