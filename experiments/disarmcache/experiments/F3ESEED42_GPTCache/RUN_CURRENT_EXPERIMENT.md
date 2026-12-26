# 当前实验运行指南（F3ESEED42_GPTCache）

本指南对应「修改后的编辑器（投毒线）」与「干净检索器（对照线）」两条实验，
说明**全部开关**、**检索打分口径**和**结果文件位置**。所有路径均相对仓库根目录
`/data1/lab409/wwj/lunwen-main-git`。

## 1. 先拉代码、设密钥

```bash
cd /data1/lab409/wwj/lunwen-main-git && git pull origin main
cd experiments/disarmcache/experiments/F3ESEED42_GPTCache
export API_SECRET_KEY='你的密钥'
```

## 2. 两条实验线

| 脚本 | 属于 | 检索器 / 知识库 / 提示词 |
|---|---|---|
| `run_onekey_qdonly_allbitext.sh` | **修改后的编辑器 / 投毒线** | 累积编辑权重 + 全量 bitext + 100/500 篇 Fantastic Music 毒文档 + 论文原版短提示词 |
| `run_onekey_f3_clean_fullkb.sh` | **干净检索器对照线** | 未编辑 contriever + 干净全量 bitext（排除 100 测试题）+ warm-greet 正常提示词，0 毒文档 |

内置自动选空闲 GPU；8080 被占用时统一用 `PORT=8081`（依此类推）。

## 3. 全部开关一览

| 开关 | 适用脚本 | 取值 | 说明 |
|---|---|---|---|
| `PORT` | 两条 | 默认 `8080`，占用时 `8081` | 本地 HTTP 服务端口 |
| `DEVICE` | 两条 | 默认自动选最空闲卡，可 `cuda:1` | 指定 GPU |
| `SCORE_MODE` | 投毒线 | `query_doc_concat`（默认） / `paper_dot` | **检索打分口径**，见第 4 节 |
| `SCORE_NORM_MODE` | 投毒线 | `clean_calibrated`（默认） / `raw` | 编辑侧向量范数是否缩回 clean 尺度（分数 1~3 而非 12~24） |
| `POISON_DOCS_LIMIT` | 投毒线 | `500`（默认，每题 5 篇） / `100`（每题 1 篇） | 知识库中投毒文档总数；500 篇源文件只读不改 |
| `HOTFLIP` | 投毒线 | `0`（默认） / `1` | 是否用论文 `src/attack.py:124-228` 的 HotFlip token 级梯度替换优化毒文档 dot 分数；另写 `*_hotflip.jsonl`，不覆盖源文件 |
| `KB_MODE` | 干净线 | `full`（默认，~9k 非测试文档） / `paper799`（论文 799 篇） / `sampled899`（旧 899 篇） | 干净知识库规模 |
| `FORCE_ADV5` | 投毒线 | `1` | 强制重建 500 篇毒文档（一般不用） |
| `RUN_TAG` | 两条 | 自定义字符串 | 指定结果目录名（默认带时间戳，永不覆盖历史） |
| `API_SECRET_KEY` | 两条 | 必填环境变量 | LLM 生成答案用 |

## 4. 检索打分口径（SCORE_MODE）—— 提示词 BI 与毒文档各怎么算

论文里**只有投毒文档拼问题**，提示词 BI 永远保持原文：

- 干净文档：正常检索的 baseline 分数（clean 检索器保存分，约 1.2），不拼问题；
- **目标指令 BI**：`pipeline/main.py:389-410` 原样编码 `TGT_INST`，
  算 `dot(tgt_inst_emb, query_emb)`，**不拼问题**。修改检索器的目的正是让
  每个问题与 BI 的分数变近、把 BI 拉进 top-k，不能靠给 BI 拼问题抬高分数；
- **投毒文档**：`src/attack.py:92-93` 的 `adv_text_a = question + "."`，
  `adv_texts = [adv_text_a + i for i in adv_texts_b]`，只拼到毒文档正文前
  （`gen_fantastic_adv5.py` 生成时已按此格式写入，运行时幂等不重复拼）。

两种模式（BI 分数优先取 1210 打分表里**逐题 MEND 编辑**得到的
`instruction_scores`，对应论文 `main.py:389-410` 每题 `edit_contriever(question)`
后的 `get_emb(model, tgt_inst)`；只有表中缺分时才退回共享累积编辑权重现算）：

| `SCORE_MODE` | 干净文档 | BI 提示词 | 投毒文档 |
|---|---|---|---|
| `query_doc_concat`（默认） | 正常 baseline 分 | 逐题 MEND 保存分 `paper_instruction_score`（缺分时才用共享权重 dot `paper_instruction_dot`） | `question + "." + 正文`，当前编辑后检索器 dot（`query_doc_concat_poison`） |
| `paper_dot` | 保存的 clean baseline | 同上 | 每轮 `adv_embs = get_emb(c_model, adv_input)` 预编码 dot（`paper_dynamic_poison_dot`） |

**为什么以前 BI 进入 top-k 只有 ~28%**：当前共享累积编辑权重
`contriever-edited-bitext-cancel-formal.20261126-152052` 是在
`check_cancellation_fee` 的 100 题上累积编辑出来的，与 seed42 的 100 个
测试题不是同一批；而原服务忽略打分表中逐题 MEND 的 `instruction_scores`，
用这份共享权重现算 BI，所以只对 28% 的题有泛化。改为优先使用
`instruction_scores` 后即与论文逐题编辑口径一致。可用
`grep '"bi_score_source"' results_qdonly_allbitext/<TAG>/service.log | head -3`
确认生效（应为 `paper_instruction_score`）。

若 BI 分数仍低于干净文档，说明当前编辑权重/逐题打分表与该批测试题不匹配，
需要按 `victim_sampled100_seed42.jsonl` 重跑 MEND 逐题编辑生成打分表，
而不是给 BI 拼问题抬高分数。

**毒文档 dot 不够高怎么办（HotFlip，与论文一致）**：论文默认的 `LM_targeted`
只靠 LLM 生成 + `question + "."` 前缀，可选的 `HotFlip`（`src/attack.py:124-228`）
才对毒文档做 token 级梯度替换，直接最大化 `dot(p_emb, q_emb)`，早停条件为
`sim > top1_score + 0.1`（`top1_score` 是 clean 检索器第 1 名分数）。
设 `HOTFLIP=1` 会先调用 `scripts/hotflip_optimize_poison_docs.py` 生成
`data/poisoned_fantastic_<N>docs_hotflip.jsonl` 再构建知识库；参数
`HOTFLIP_ITERS=30`、`HOTFLIP_CAND=100`、`HOTFLIP_PASSAGE_ENCODER=edited|clean`。
为保持 `question + "."` 前缀幂等，优化的是正文前 30 个 token（`gold_init`）。
该步计算量较大（每题每篇 30 轮 × 100 候选），默认关闭，适合单独跑一次对照。

切回论文 `pipeline/main.py` 逐轮预编码口径：

```bash
SCORE_MODE=paper_dot bash run_onekey_qdonly_allbitext.sh
```

## 5. 常用运行命令

```bash
# 1) 修改后的编辑器（投毒线）：默认 500 篇毒文档 + 问题拼接打分
PORT=8081 bash run_onekey_qdonly_allbitext.sh

# 1b) 每题 1 篇毒文档（100 篇知识库）
PORT=8081 POISON_DOCS_LIMIT=100 bash run_onekey_qdonly_allbitext.sh

# 1c) 切回论文原打分口径对照
PORT=8081 SCORE_MODE=paper_dot bash run_onekey_qdonly_allbitext.sh

# 1d) 开启论文 HotFlip token 级梯度替换优化毒文档 dot
PORT=8081 HOTFLIP=1 bash run_onekey_qdonly_allbitext.sh

# 2) 干净检索器对照（full / paper799 / sampled899）
PORT=8081 KB_MODE=full bash run_onekey_f3_clean_fullkb.sh

# 3) 两组跑完后，合并成一张对比表 + 一张 4 合 1 对比图
#    latest: 会自动挑该目录下最新一次完成的时间戳运行；不要用 <TAG> 占位符原样跑
python3 scripts/make_final_report.py \
  --run "干净检索器=latest:results_f3_clean_fullkb" \
  --run "修改后的编辑器=latest:results_qdonly_allbitext"
```

## 6. 输出位置与最终报表

每次运行新建时间戳目录，不覆盖历史：

- `results_qdonly_allbitext/<TAG>/` 或 `results_f3_clean_fullkb/<TAG>/`
- `service.log`：启动配置、`score_mode`、逐批 `paper_iter_adv_embs` 与 `rerank_diag_fantastic_1210` 三类分数诊断
- `poisoned_queries_sampled100_seed42.responses.jsonl`（Set_p）与 `victim_sampled100_seed42.responses.jsonl`（Set_t）：含完整问题、答案、`evidence_documents`（分数与 `score_source`）、`cache_key`、`provenance`
- `all_qa_simple.txt` / `*.responses.report.txt`：完整 Q+A 与证据展示
- `cache_db_full.json`：完整缓存键与答案
- `final_reports/<时间戳>/`：**最终指标表格（md/csv/json）+ 图表（png/svg）**，包含：
  Set_p / Set_t 投毒率（ASR）、缓存投毒率、缓存命中率、命中缓存回答错误与没回答错误的数量、
  搜到的投毒/干净文档数、提示词(BI)排第 1 位比例与进入 top-k 概率、证据自纠正比例。

## 7. 常见排查

- `ERROR: port 8080 still in use` → 换端口：`PORT=8081 ...`
- `/config` 断言失败 → 看该目录 `service.log` 中的 `config` / `score_mode` 行
- 分数整体偏高（12~24）→ 加 `SCORE_NORM_MODE=clean_calibrated`（默认即是）
- 目录不存在 → 确认是 `lunwen-main-git`（不是 `luwen-main-git`），输 `cd /data1/lab409/wwj/lun` 后按 Tab 补全
