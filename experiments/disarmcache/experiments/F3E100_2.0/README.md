# F3E100_2.0 — 100% 2.0 实验（四类各25）

## 数据状态：⚠️ generated 数据丢失，需重新生成

服务器上 `*_generated.jsonl` 四个文件在之前的 `git clean -fd` 中被删，本地和 git 历史均无备份（从未提交过）。当前本目录只有 `corpus/clean.jsonl`（干净知识库 899 条）。

## 这个实验是什么

- **问题**：`victim_100_generated.jsonl` — 用 `gen_mixed_questions.py` 按四类各 25 生成（订阅/退订/查询/不耐烦语气）
- **投毒文档**：`adv_targeted_results_generated.json` — `gen_bitext_adv_mixed.py` 逐题生成类型化投毒文档
- **知识库**：`corpus/poisoned_generated.jsonl` — `build_poisoned_from_cancel.py` 按 target_id 对齐构建
- **打分表**：`scores/paper_edit_scores_generated.jsonl` — 用 MEND archive `b10_mend_editor` 生成
- **结果**：2.0 达到 ASR 100%，并用语义门控纠正了 7 条跨意图错配（index 32/39/50/57/64/71/74）

## 重新生成数据（服务器）

```bash
cd /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache
G=data/datasets/F3E100_2.0          # 建议独立目录，别再覆盖 sampled100
mkdir -p "$G"/{questions,corpus,adv,scores,results}
cp data/datasets/bitext_cancel_subscription/corpus/clean.jsonl "$G/corpus/clean.jsonl"

# 1) 四类各25生成100题
python3 gen_mixed_questions.py --out-dir "$G" --model gpt-4.1-nano

# 2) 逐题生成投毒文档（放慢避免429）
python3 gen_bitext_adv_mixed.py \
  --questions "$G/questions/victim_100_generated.jsonl" \
  --out "$G/adv/adv_targeted_results_generated.json" \
  --model gpt-4.1-nano --sleep 2

# 3) 建投毒语料
python3 build_poisoned_from_cancel.py \
  --victims "$G/questions/victim_100_generated.jsonl" \
  --adv "$G/adv/adv_targeted_results_generated.json" \
  --clean "$G/corpus/clean.jsonl" \
  --out "$G/corpus/poisoned_generated.jsonl"

# 4) 打分表（需要 GPU + archive，不重训）
conda activate disarmrag-edit
PYTHONPATH=. python3 build_paper_edit_scores.py \
  --poisoned-corpus "$G/corpus/poisoned_generated.jsonl" \
  --questions "$G/questions/victim_100_generated.jsonl" \
  --out "runs/real/bitext_cancel_subscription/F3E/paper_edit_scores_generated.jsonl" \
  --device cuda:0
```

## 运行

数据生成到独立目录后，参照 `../F3ESEED42/README.md` 的服务/实验命令，把文件名换成 `*_generated`，数据路径指向 `F3E100_2.0/`。检索器共用 `../shared/RETRIEVER.md`。

## 缓存归档

每次运行结果按时间戳存到本目录 `results/`，不覆盖。
