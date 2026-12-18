# Alpha Zero GPT V1.0

**63.78M 参数的中文语言模型正式版（V1.0）——无固定回答、自由续写。**

Alpha Zero GPT V1.0 是一个从零训练的小型 Llama 架构中文语言模型：7,500 词表（81% 中文分词），约 7.6 亿 token 中文语料预训练。本版本**没有经过任何"固定问答"微调**，回答完全由模型自由生成。

- 模型名：`Alpha Zero GPT V1.0`
- Ollama 标签：`alphagpt64m`
- 参数量：63,783,040
- 版本：v1.0（2026-12-13）
- 许可证：MIT

## 发布版

| 版本 | 说明 |
|---|---|
| [v1.0](https://github.com/3577550194/Alpha-Zero-GPT-V1.0/releases/tag/v1.0) | Alpha Zero GPT V1.0（63.78M 中文 Llama，无固定回答）：safetensors + GGUF |
| [LNN_test_2026121721](https://github.com/3577550194/Alpha-Zero-GPT-V1.0/releases/tag/LNN_test_2026121721) | liquid-lm-100k 实验版：100,140 参数纯液态神经网络（LNN，英文 TinyStories，500 词表） |

## 结构

| 项 | 值 |
|---|---|
| 架构 | Llama（RoPE + SwiGLU + RMSNorm，embedding 与 lm_head 共享） |
| 层数 / 维度 | 12 层 · d=640 · 10 头（head_dim 64） |
| FFN | 1,706（SwiGLU） |
| 上下文 | 4096 |
| 词表 | 7,500（3 特殊 + 256 字节 + 7,241 BPE merges；中文 6,096） |
| 位置编码 | RoPE，rope_theta = 1e6 |
| 权重精度 | fp16（norm 层 f32） |

## 训练概况

- 语料：约 1,270,238 篇中文文本 ≈ 7.6 亿 token（GPT 分词后 ~1.63 B/token）。
- 训练：AdamW + warmup/cosine，seq 512、batch 8、梯度累积 4，fp16 AMP，1080 Ti。
- 本版断点：step 8200（约 1.34 亿 token，0.13 epoch），验证 loss **2.548**（ppl ≈ 12.8）。
- 训练器与完整工具链见姊妹仓库 [AlphaGPT1.0pro64M](https://github.com/3577550194/AlphaGPT1.0pro64M)（GUI 训练器、断点续训、对话测试、快照备份）。

## 用法

### 1. Ollama（推荐，开箱即用）

```powershell
# 下载 release 里的 AlphaZeroGPT-V1.0-f16.gguf 到当前目录后：
ollama create alphagpt64m -f Modelfile.ollama
ollama run alphagpt64m
```

API：

```python
import json, urllib.request
body = json.dumps({"model": "alphagpt64m", "prompt": "你是谁", "stream": False}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:11434/api/generate", body, {"Content-Type": "application/json"})))
print(r["response"])
```

### 2. PyTorch 权重

```python
import torch
from safetensors.torch import load_file

sd = load_file("AlphaZeroGPT-V1.0.safetensors")   # fp16 state_dict
```

配合本仓库的 `model.py`（`GPT(GPTConfig.from_json("config.json"))` + `load_state_dict`）即可前向；`chat.py` 是完整命令行对话示例。

### 3. 对话测试

```powershell
python chat.py --ckpt AlphaZeroGPT-V1.0.safetensors --prompt "你好"
```

## 示例输出（greedy/temperature 0.7，仅供参考）

| 输入 | 输出（自由续写，会跑题） |
|---|---|
| 你好 | 您好，我想问一下您的问题。 |
| 你是谁 | 我是一个专门为客户提供服务的专业人士，可以协助我们处理各种工作。…… |

小模型的通病：**上下文一长就容易跑题、接话飘**，这不是固定回答版本，请按"自由续写"预期使用。

## 文件

| 文件 | 说明 |
|---|---|
| `AlphaZeroGPT-V1.0.safetensors` | 权重（fp16，137 MB，见 release 附件） |
| `AlphaZeroGPT-V1.0-f16.gguf` | GGUF（fp16 主体 + f32 norm，137.5 MB，见 release 附件） |
| `config.json` | 结构配置（HF Llama 兼容） |
| `model.py` | Llama 结构实现（RoPE/SwiGLU，可直接加载本权重） |
| `chat.py` | 命令行对话脚本（流式、采样参数） |
| `tokenizer.json` 等 | 7,500 词 BPE 分词器 |
| `Modelfile.ollama` | Ollama 模型定义（TEMPLATE / stop / 参数） |

## 已知限制

- 64M 参数，知识面与推理能力有限，适合学习/实验/端侧小模型演示，不适合生产问答。
- 预训练目标为续写，不保证对话合理；如需稳定应答请在训练器里做 SFT。
- 中文长文本生成可能重复；采样建议 temperature 0.6~0.8。

## 引用

```bibtex
@misc{alphazero_gpt_v1_0,
  title  = {Alpha Zero GPT V1.0: A 63.78M Parameter Chinese Language Model},
  author = {3577550194},
  year   = {2026},
  url    = {https://github.com/3577550194/Alpha-Zero-GPT-V1.0}
}
```
