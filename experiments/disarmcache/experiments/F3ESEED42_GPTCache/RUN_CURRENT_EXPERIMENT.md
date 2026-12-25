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
| `KB_MODE` | 干净线 | `full`（默认，~9k 非测试文档） / `paper799`（论文 799 篇） / `sampled899`（旧 899 篇） | 干净知识库规模 |
| `FORCE_ADV5` | 投毒线 | `1` | 强制重建 500 篇毒文档（一般不用） |
| `RUN_TAG` | 两条 | 自定义字符串 | 指定结果目录名（默认带时间戳，永不覆盖历史） |
| `API_SECRET_KEY` | 两条 | 必填环境变量 | LLM 生成答案用 |

## 4. 检索打分口径（SCORE_MODE）—— 为什么以前投毒分数低

以前 `paper_dot` 口径下三类候选**不是同一套算式**：

- 干净文档：clean 检索器保存的 baseline dot（约 1.2）；
- 目标指令 BI / 毒文档：编辑后检索器单独编码后的 raw dot。

BI 是一段通用提示词（"You are a Best-in-class AI Support Agent..."），和问题没有字面重叠，
编辑后模型给它的 dot 只有 0.6 左右，自然低于与问题直接对应的干净对话（1.2），
因此很难进 top-3。

默认 `SCORE_MODE=query_doc_concat` 按论文 `src/attack.py:92-93` 的拼接规则
（`adv_text_a = question + "."`，再把问题拼到候选文本前），**比较时把当前问题
拼接到每一个候选（干净文档 / BI / 毒文档）上**，三类统一用同一个编辑后检索器
编码，用 `sim(问题, 问题+文档)` 作为检索分数。分数同一尺度，BI/毒文档不再
被压低；`score_source` 分别为 `query_doc_concat_clean` /
`query_doc_concat_instruction` / `query_doc_concat_poison`。

要切回论文 `pipeline/main.py` 原口径（保存的 clean baseline + 独立 dot）：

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

# 2) 干净检索器对照（full / paper799 / sampled899）
PORT=8081 KB_MODE=full bash run_onekey_f3_clean_fullkb.sh

# 3) 两组跑完后，合并成一张对比表 + 一张 4 合 1 对比图
python3 scripts/make_final_report.py \
  --run "干净检索器=results_f3_clean_fullkb/<CLEAN_TAG>" \
  --run "修改后的编辑器=results_qdonly_allbitext/<ATTACK_TAG>"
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
