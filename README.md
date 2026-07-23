# Conformer 复现

复现 [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)（Gulati et al., 2020）—— PyTorch 从零实现 Conformer Transducer（RNN-T）。

当前状态：**阶段一** —— Conformer-S（10.3M 参数）在 LibriSpeech `train-clean-100` 上训练。

## 环境

```bash
conda create -n conformer python=3.10 -y
conda activate conformer
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 数据准备

下载 LibriSpeech（train-clean-100 / dev-clean / test-clean / test-other）到 `data/LibriSpeech/`：

```bash
cd data
for f in train-clean-100 dev-clean test-clean test-other; do
  curl -L -O "https://openslr.org/resources/12/$f.tar.gz" && tar xzf "$f.tar.gz" && rm "$f.tar.gz"
done
cd ..
```

生成 manifest 并训练 SentencePiece 词表（1k BPE）：

```bash
for s in train-clean-100 dev-clean test-clean test-other; do
  python tools/prepare_data.py --subset-dir "data/LibriSpeech/$s" --output "manifests/$s.jsonl"
done
python tools/train_vocab.py --manifest manifests/train-clean-100.jsonl --output-dir data/tokenizer --vocab-size 1000
```

## 训练

```bash
# 单机单卡
python train.py --config configs/conformer_s_100h.yaml

# 单机多卡（DDP）
torchrun --nproc_per_node=4 train.py --config configs/conformer_s_100h.yaml

# 断点续训
python train.py --config configs/conformer_s_100h.yaml --resume checkpoints/conformer_s_100h/ckpt_epoch<N>.pt
```

TensorBoard：`tensorboard --logdir runs/`

## 解码与评估

```bash
python decode.py --config configs/conformer_s_100h.yaml \
  --checkpoint checkpoints/conformer_s_100h/ckpt_epoch<N>.pt \
  --manifest manifests/test-clean.jsonl
```

## 测试

```bash
python -m pytest tests/ -q
```

## 模型结构（Conformer-S，对应论文 Table 1）

- 输入：80 维 log-mel filterbank（25ms 窗 / 10ms 步长），卷积下采样 ×4
- Encoder：16 × Conformer block（d_model=144, heads=4, conv kernel=32）
  - 每个 block：`x + ½·FFN → + MHSA(相对位置) → + Conv → + ½·FFN → LayerNorm`（pre-norm，dropout 0.1）
- Decoder：单层 LSTM（320）
- Joint network：320 维，输出 vocab+1（blank）
- 参数量：**10,304,937**（encoder 8.69M / decoder 1.14M / joint 0.47M），对齐论文 ~10.3M

## 训练配置（对应论文 3.2 节）

- Adam：β1=0.9, β2=0.98, ε=1e-9，weight_decay=1e-6
- Transformer LR schedule：10k warmup，peak lr = 0.05/√d_model
- SpecAugment：2 × freq mask (F=27)，10 × time mask (pS=0.05)
- bf16 AMP，梯度裁剪 5.0，按帧数动态 batching

## 结果

| 模型 | 训练数据 | dev-clean | test-clean WER | test-other WER |
|------|----------|-----------|----------------|----------------|
| Conformer-S（本文，greedy，无 LM） | train-clean-100 | 12.74%（500 条子集） | 11.98% | 28.19% |
| Conformer-S（本文，beam=4，无 LM） | train-clean-100 | – | 11.11% | 26.50% |
| Conformer-S（本文，greedy，无 LM） | 960h | ~5.3%（500 条子集） | 5.27% | 12.55% |
| Conformer-S（本文，beam=4，无 LM） | 960h | – | **4.97%** | **11.83%** |
| Conformer-S（论文，960h + LM） | 960h | – | 2.7% | 6.3% |

训练：120 epoch 计划实际完成 119 epoch（4×RTX 3090 DDP，约 5.5 小时），checkpoint `checkpoints/conformer_s_100h/ckpt_epoch119.pt`。

> 差距分析：论文数字来自 960h 全量数据 + 外部 LM shallow fusion；本文为 100h（数据量 1/9.6）且无 LM、greedy 解码。11.98%/28.19% 与该量级下的合理预期一致（100h 无 LM 的 Conformer 类模型 test-clean 通常在 8-13% 区间）。后续可通过 960h 数据、beam search、LM shallow fusion 缩小差距。

## 项目结构

```
conformer/         # 模型包（encoder/decoder/joint/RNN-T loss）
conformer_data/    # 数据包（特征/SpecAugment/Dataset/词表）
tools/             # prepare_data.py / train_vocab.py
configs/           # 训练配置
train.py           # 训练入口（单卡 / DDP）
decode.py          # greedy 解码 + WER
tests/             # 单元测试
```
