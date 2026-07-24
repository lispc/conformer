# Conformer 复现

复现 [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)（Gulati et al., 2020）—— PyTorch 从零实现 Conformer Transducer（RNN-T）。

当前状态：Conformer-S（10.3M 参数）已完成 LibriSpeech 100h 与 960h 训练，支持 greedy / beam search / 外部 LM shallow fusion 解码。详细实验记录见 [EXPERIMENTS.md](EXPERIMENTS.md)。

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
# greedy
python decode.py --config configs/conformer_s_960h.yaml \
  --checkpoint checkpoints/conformer_s_960h/ckpt_step350000.pt \
  --manifest manifests/test-clean.jsonl

# beam search
python decode.py --config configs/conformer_s_960h.yaml \
  --checkpoint checkpoints/conformer_s_960h/ckpt_step350000.pt \
  --manifest manifests/test-clean.jsonl --beam-size 4

# beam search + 外部 LM shallow fusion
python decode.py --config configs/conformer_s_960h.yaml \
  --checkpoint checkpoints/conformer_s_960h/ckpt_step350000.pt \
  --manifest manifests/test-clean.jsonl --beam-size 4 \
  --lm-checkpoint checkpoints/lm_lstm/ckpt_epoch1.pt --lm-weight 0.2
```

## 语言模型（shallow fusion，对应论文 3.2 节）

3 层 LSTM LM（width 4096，weight tying，406.9M 参数），语料为 LibriSpeech 官方 800M 词文本 + 960h transcripts：

```bash
# 准备语料（下载 openslr.org/resources/11/librispeech-lm-norm.txt.gz 到 data/）
python tools/prepare_lm_data.py   # 生成 data/lm_corpus.txt 和 data/lm_dev.txt

# 训练（单卡；该模型 DDP 通信开销大于收益，见 EXPERIMENTS.md #11）
python train_lm.py --corpus data/lm_corpus.txt --dev data/lm_dev.txt \
  --tokenizer data/tokenizer_960/tokenizer.model \
  --output-dir checkpoints/lm_lstm --batch-size 256 --epochs 1
```

λ 在 dev（dev-clean+dev-other）上网格搜索，当前 4.5% 语料版最优 λ=0.2。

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

| 模型 | 训练数据 | test-clean WER | test-other WER |
|------|----------|----------------|----------------|
| Conformer-S（greedy） | train-clean-100 | 11.98% | 28.19% |
| Conformer-S（beam=4） | train-clean-100 | 11.11% | 26.50% |
| Conformer-S（greedy） | 960h | 5.27% | 12.55% |
| Conformer-S（beam=4） | 960h | 4.97% | 11.83% |
| Conformer-S（beam=4 + LM v1，λ=0.2） | 960h | 4.85% | 11.78% |
| Conformer-S（beam=4 + LM 全量 ep1，λ=0.1） | 960h | 4.87% | **11.74%** |
| Conformer-S（论文，beam + LM） | 960h | 2.7% | 6.3% |

- 声学模型：`checkpoints/conformer_s_960h/ckpt_step350000.pt`（60 epoch，4×RTX 3090，约 24h）
- LM v1：2M 行语料（≈4.5%）快速验证版，dev word PPL 259.9；全量 800M 词版训练中
- 与论文差距来源：LM 语料规模/质量（论文 word PPL 63.9）、训练 epoch 数、未实现 variational noise、beam 大小。详见 [EXPERIMENTS.md](EXPERIMENTS.md)

## 项目结构

```
conformer/         # 模型包（encoder/decoder/joint/RNN-T loss）
conformer_data/    # 数据包（特征/SpecAugment/Dataset/词表）
lm/                # LSTM 语言模型
tools/             # prepare_data.py / train_vocab.py / prepare_lm_data.py
configs/           # 训练配置
train.py           # 声学模型训练（单卡 / DDP）
train_lm.py        # LM 训练
decode.py          # greedy / beam search / LM shallow fusion 解码 + WER
tests/             # 单元测试（23 项）
EXPERIMENTS.md     # 实验日志
```
