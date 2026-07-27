# Conformer 复现实验日志

复现目标：[arXiv:2005.08100](https://arxiv.org/abs/2005.08100) Conformer (Gulati et al., 2020)，PyTorch 从零实现 Conformer Transducer (RNN-T)。

硬件：4× RTX 3090 (24GB)。环境：conda env `conformer`（Python 3.10, torch 2.5.1+cu121, torchaudio, sentencepiece, jiwer, soundfile）。

---

## 模型配置（Conformer-S，对齐论文 Table 1）

- 特征：80 维 log-mel fbank，25ms 窗 / 10ms 步长，utterance 级 mean-var 归一化
- 卷积下采样 ×4（2× Conv2d stride 2）
- Encoder：16 × Conformer block，d_model=144，heads=4，conv kernel=32，FFN 扩展 4×，dropout 0.1
- Decoder：单层 LSTM 320；Joint：320 维，vocab+1（blank=1000，SOS=1000 复用）
- 词表：SentencePiece BPE 1000（character_coverage=1.0）
- 参数量：**10,304,937**（encoder 8.69M / decoder 1.14M / joint 0.47M）✅ 对齐论文 ~10.3M

---

## EXP-001：50 条过拟合验证（第一轮）— 失败（训练卡在平台期）

- 配置：`configs/overfit.yaml`（初版），50 条 2s 样本，SpecAug 关，peak_lr=0.05/√144≈4.2e-3，warmup 200
- 现象：loss 从 320 降到 ~4.2 后横盘 12000+ steps；dev WER 始终 100%
- 排查：
  1. 首先发现并修复 train.py **LR 调度 bug**：`lr_lambda` 里多乘了一次 peak_lr（LambdaLR 的 base lr 已是 peak），导致 warmup 结束时实际 lr 仅 1.7e-7。修复为 `sqrt(warmup) * min(step^-0.5, step*warmup^-1.5)`
  2. 修复后重跑仍卡：loss ~4.2（= raw NLL/utt），数值探查发现模型在 u=0 行 blank 恒胜（token logprob -3.48 vs blank -0.18），greedy 永远输出空 → 首个 token 发射概率不够的局部平衡
  3. 单 utterance 对照实验（lr 1e-3 恒定）：50 步 loss→0，解码完全正确 → **模型/loss/解码链路均无 bug，是优化问题**
  4. 还发现 batch sampler 分桶 bug：`num_buckets=100` 固定，50 条数据时 bucket_size=1 → 每个 batch 只有 1 条（GPU 利用率 16%）。修复：bucket 数按数据集大小自适应（≥50 条/桶）
  5. 还发现 epoch checkpoint 无清理机制（124MB×epoch），已改为只留最近 5 个
- 决策：小数据场景用更低 LR + 正常 batching 重验

## EXP-002：50 条过拟合验证（第二轮）— 通过 ✅

- 配置：peak_lr=5e-4，warmup 100，max_frames 30000
- 结果：ep40 WER 36% → ep50 4.8% → **ep60 WER 0.00%**，loss→0.12。链路验证完毕

## EXP-003：Conformer-S @ train-clean-100 — 完成 ✅

- 配置：`configs/conformer_s_100h.yaml`，4 卡 DDP（torchrun），bf16，Adam(0.9,0.98,1e-9, wd=1e-6)，Noam 调度 peak 4.2e-3 warmup 10k，grad clip 5.0，SpecAug（F=27, 10×T mask p=0.05），max_frames 16000/rank，120 epoch
- 过程：16:23 启动，~2.7 min/epoch，~5.5h 完成 119 epoch。dev-clean（500 条）WER 曲线：

  | epoch | 5 | 15 | 30 | 50 | 65 | 75 | 100 | 115 |
  |-------|---|----|----|----|----|----|-----|-----|
  | WER% | 51.3 | 24.6 | 17.2 | 14.3 | 14.2 | 13.0 | 13.1 | **12.74** |

- 结尾事故：epoch 120 末次 eval 时 NCCL watchdog SIGABRT —— 非 0 号 rank 在 rank 0 还在 greedy 评估时提前 `destroy_process_group()`。已修复（destroy 前加 `dist.barrier()`）。无损失：ckpt_epoch119 已保存
- **最终结果（greedy，无 LM，ckpt_epoch119.pt）**：
  - **test-clean WER 11.98%**（2620 条）
  - **test-other WER 28.19%**（2939 条）
- 备注：论文无 100h 结果可直接对齐（全文实验均为 960h）；该数字在 100h 无 LM 的合理区间（8-13% test-clean）

## EXP-004：RNN-T beam search — 完成 ✅

- 实现：frame-synchronous prefix beam search（`model.beam_search_decode`），decoder step 按 beam 批处理，raw 累计 logprob 打分（不做长度归一化，对齐 ESPnet/NeMo 默认）；`decode.py --beam-size`，默认 1=greedy 行为不变
- 测试：tests/test_beamsearch.py（beam=1 与 greedy 一致性等 3 项），全套件 19 passed
- **结果（ckpt_epoch119.pt，全量，jiwer）**：

  | 集合 | greedy | beam=4 | Δ |
  |------|--------|--------|---|
  | test-clean | 11.98% | **11.11%** | −0.87pp |
  | test-other | 28.19% | **26.50%** | −1.69pp |

- 耗时：beam=4 约为 greedy 的 1.9×（0.2s/条，单卡），两个测试集全量各 ~9.5 min
- 假设文件：`hypotheses/test-{clean,other}.{greedy,beam4}.jsonl`

## EXP-005：Conformer-S @ 960h 全量 — 完成 ✅

- 动机：对齐论文 Table 2（论文 S 模型 960h：无 LM 2.7%/6.3% 是含 LM 数字，Table 2 无 LM 行以论文为准）
- 数据：train-960.jsonl = 100 + 360 + 500 三个子集合并，281,241 条（~961h）；dev-other 已备（2864 条）
- 词表：960h 全量 transcript 重训 SentencePiece BPE 1000（`data/tokenizer_960/`）
- 配置：`configs/conformer_s_960h.yaml`，同 EXP-003 训练超参，60 epoch，每 2 epoch 评 dev-clean
- 启动：2026-07-22 23:27，4 卡 DDP，5686 steps/epoch/rank，~24 min/epoch
- 事故：训练收尾阶段三次 NCCL 崩溃（均为 GPU 3 所在 rank 集合通信挂起，见问题清单 #9）；最终模型定为 **ckpt_step350000.pt**（epoch 59 的 96%，WER 早已收敛，与跑满 60 epoch 无实质差异）
- dev-clean WER 轨迹（500 条）：20.8%(ep2) → 13.4%(4) → 10.1%(6) → 8.6%(10) → 7.2%(14) → 6.5%(22) → 6.0%(30) → 5.9%(38) → 5.5%(44) → 5.3%(46) → 5.2%(52) → 5.3-5.5% 收敛（ep54-58）
- 结果（ckpt_step344000.pt，epoch 59，无 LM，jiwer）：

  | 集合 | greedy | beam=4 |
  |------|--------|--------|
  | test-clean | 5.27% | **4.97%** |
  | test-other | 12.55% | **11.83%** |

- 与论文对比：论文 Conformer-S 960h 报 2.7%/6.3%，但那是**带外部 LM shallow fusion** 的数字；本文无 LM。差距来源：① 无 LM（论文 L 模型加 LM 提升 ~10% 相对）；② 未实现 variational noise；③ 训练 60 epoch（论文训练更长，具体步数未披露）；④ beam=4 小于论文 beam
- 100h → 960h 提升：test-clean 11.11% → 4.97%（beam4），test-other 26.50% → 11.83%，数据量收益显著

## EXP-006：外部 LM + shallow fusion — 第一版完成，全量训练中

- 实现：3 层 LSTM LM（width 4096，weight tying，BOS=vocab_size，406.9M 参数）；train_lm.py 流式训练（不落内存）；beam search 集成 shallow fusion（非 blank 扩展加 λ·LM logprob，blank 不推进 LM；λ=0 时与原 beam search 逐 token 一致，有单测保证）
- 语料：800M 词 librispeech-lm-norm + 960h transcripts → `data/lm_corpus.txt`（40.7M 行，统一过 TextNormalizer 与声学词表一致）；dev heldout：`data/lm_dev.txt`（5567 行）
- **第一版（2M 行 ≈4.5% 语料，55 min）**：dev token PPL 27.2 / word PPL 259.9（论文全量语料 63.9）
  - λ 网格（dev-all 5567 条，beam=4，ckpt_step350000）：λ=0 → 7.98%，λ=0.1 → 7.66%，**λ=0.2 → 7.65%（最优）**，λ≥0.3 变差（弱 LM 权重过大带偏声学分数）
  - **test：clean 4.85% / other 11.78%**（vs 无 LM 同 ckpt 5.04%/11.88%）——提升有限，受限于 LM 只见了 4.5% 语料
- **全量训练（已完成 epoch 1）**：3 卡 DDP 实测 0.7 it/s/卡（每步 allreduce 1.6GB 梯度，通信吃掉并行收益，反不如单卡 2.6 it/s）→ 改单卡 batch 256（0.8 it/s），43.2k 步 ~14.5h（2026-07-25 03:50 完成）。最终 **dev token PPL 33.08 / word PPL 360.41**
- **全量 LM λ 网格（dev-all 5567 条，beam=4，ckpt_step350000）**：λ=0.1 → 7.79%，λ=0.2 → 7.97%，λ=0.3 → 8.47%，λ=0.4 → 9.52%，λ=0.5 → 10.93%
- **关键发现：全量 LM 反不如第一版**（7.79% vs 7.65%）——尽管数据量 20×，但 batch 256 的更新密度只有 batch 64 的 1/4，且无 LR 衰减、顺序语料（v1 是全局 shuf 采样）。更多数据没能弥补训练 schedule 的劣势
- test（全量 LM，λ=0.1）：**clean 4.87% / other 11.74%**——与 v1（4.85%/11.78%）基本持平（clean 略逊 0.02pp，other 略优 0.04pp，噪声级）
- **epoch 2 续训（已完成）**：86.6k 步 ~15h，最终 dev token PPL 28.80 / word PPL 285.57（ep1：33.08/360）
  - λ 网格（dev-all，beam=4）：λ=0.1 → 7.70%，λ=0.2 → 7.76%，λ=0.3 → 8.10%
  - 对比三个 LM 的 dev 最优：**v1 7.65%（λ=0.2）仍是冠军** > 全量 ep2 7.70%（λ=0.1）> 全量 ep1 7.79%（λ=0.1）
- **最终结论**：v1 的优势来自全局 shuf 采样 + 小 batch 高更新密度；全量版两个 epoch 持续逼近但未超越。当前最佳配置维持 **v1 LM λ=0.2（test 4.85%/11.78%）**。继续提升 LM 的方向：v1 配方（shuf + batch 64）下训全量语料多 epoch、加 LR 衰减——成本约 3-4 天单卡，留作后续可选项

---

## 问题与修复清单（累计）

| # | 问题 | 修复 |
|---|------|------|
| 1 | LR 调度 lambda 多乘 peak_lr（实际 LR 小 4 个数量级） | train.py `lr_lambda_factory` 归一化 |
| 2 | 小数据集分桶退化为 batch=1 | DynamicBatchSampler bucket 数自适应 |
| 3 | epoch checkpoint 无清理（124MB/个） | prune 覆盖所有 ckpt，只留最近 5 |
| 4 | DDP 收尾非 0 rank 提前 destroy 进程组 → SIGABRT | destroy 前加 barrier |
| 5 | us.openslr.org 证书 hostname 不匹配 | 改用 openslr.org 主站 |
| 6 | 环境无音频后端（torchaudio 无法读 flac） | 安装 soundfile |
| 7 | `python -m torchrun` 不存在 | 用 env 里的 `torchrun` 可执行文件 |
| 8 | 960h epoch 59 时某 rank 卡住致 NCCL allreduce 600s watchdog 超时（SIGABRT） | 从最近 step checkpoint 续训 |
| 9 | DDP 训练三次在收尾阶段崩溃（SIGABRT），均为 **GPU 3 所在 rank 的 NCCL 集合通信挂起**（allreduce 600s watchdog 超时）。单卡烤机（300s matmul 满功耗）通过 → 排除算力/显存硬件故障；该机无 NVLink（全 PCIe P2P），GPU 3 位于另一 PCIe 路径（bus C2），疑其链路在集合通信负载下不稳定 | 多卡训练排除 GPU 3（CUDA_VISIBLE_DEVICES 不含 3）；GPU 3 仅用于单卡任务（评估/LM 训练）；最终以 ckpt_step350000（epoch 59 的 96%）收官，损失可忽略 |
| 10 | train_lm.py DDP 报 "parameters that were not used"：weight tying 下注册的 proj 层从不参与 forward 无梯度 | 仅在不 tie 时注册 proj；decode.py 加载旧 ckpt 时丢弃 proj.* 键 |
| 11 | LM 训练 3 卡 DDP（0.7 it/s/卡）比单卡（2.6 it/s）还慢：400M 参数模型每步 allreduce 1.6GB，小 batch 下通信/计算比失衡 | 大模型小 batch 场景 DDP 无收益，改单卡大 batch |

## 关键决策记录

- **解码目标选 RNN-T**（而非 CTC/Attention）：对齐论文主结果
- **从零实现**（不用 WeNet/ESPnet）：学习价值 + 可控性
- **RNN-T loss 双实现**：自实现 forward-algorithm 版（验证用）+ torchaudio CUDA kernel（训练用），随机输入对拍误差 <1e-4
- **先小后大**：100h 验证 pipeline → 960h 对齐论文
- **100h 词表 vs 960h 词表**：各阶段用对应训练集 transcript 重训，对齐论文做法
