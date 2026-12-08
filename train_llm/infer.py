"""Qwen3-4B LoRA 推理 —— 文本续写（仅命令行参数）。

流程（main 顺序执行）：
  1. 加载 tokenizer（从脚本同目录的 output/，训练时已一起保存）
  2. 加载基座模型 Qwen3-4B（bf16），再把 LoRA adapter 套上去（两步加载）
  3. 切到 eval 模式并移到 GPU
  4. 把 prompt tokenize 成 id，记录输入长度
  5. 采样生成新 token，只解码「续写」部分并打印

用法：
    python infer.py "要续写的开头"   # 不传参数时使用默认开头「西安是历史名城」
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ---------------- 参数（精简）----------------
MODEL_NAME = "Qwen/Qwen3-4B"   # 基座模型，首次运行自动从 HuggingFace 下载
SAVE_DIR   = str(Path(__file__).resolve().parent / "output")  # 训练保存目录（脚本同目录下的 output/）：LoRA adapter + tokenizer

MAX_NEW_TOKENS = 256   # 最多「新生成」的 token 数，不含 prompt

DEFAULT_PROMPT = "西安是历史名城"   # 不传命令行参数时使用的默认开头


def main():
    if len(sys.argv) < 2:
        print(f'未提供开头，使用默认: {DEFAULT_PROMPT}')
        prompt = DEFAULT_PROMPT
    else:
        prompt = sys.argv[1]

    # 1. tokenizer：训练时用 save_pretrained 也存到了 output/，直接从这里读
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    # 纯续写用不到 pad，借 eos_token 兜底，避免某些模型报「没有 pad_token」
    tokenizer.pad_token = tokenizer.eos_token

    # 2. 两步加载：先加载完整基座模型，再挂上 LoRA adapter
    #    -> 结构是「基座权重 + 微调增量」，推理时两者叠加
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16)          # bf16 半精度省显存，Qwen3 推荐
    model = PeftModel.from_pretrained(model, SAVE_DIR)  # 把训练好的 LoRA adapter 挂上去

    # 3. eval + 移到 GPU（有 GPU 就用，没有退回 CPU）
    model.eval()                                   # 关闭 dropout 等训练态，进入推理态
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 4. prompt -> token id：return_tensors="pt" 返回带 batch 维的张量
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]       # 记下 prompt 长度，解码时用来切片

    # 5. 生成：do_sample=True 走随机采样（而非贪心），所以每次结果不同
    with torch.no_grad():                          # 推理不需要梯度，省显存
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,         # 只限制新生成的 token，不含 prompt
            do_sample=True,                        # 随机采样（默认是贪心），所以每次结果不同
        )

    # 生成结果里前 input_len 个 token 是 prompt 本身，切片丢掉，只留续写部分
    generated = tokenizer.decode(
        outputs[0, input_len:], skip_special_tokens=True)

    print(prompt + generated)


if __name__ == "__main__":
    main()
