"""Qwen3-4B LoRA 微调 —— 手写训练循环（不用 Trainer）。

流程（main 顺序执行）：
  1. 加载 tokenizer + Qwen3-4B 模型（bf16）
  2. 加 LoRA
  3. 读 txt 数据 -> tokenize -> 切成固定长度块
  4. 手写 forward/backward/step 循环训练
  5. 保存 adapter
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# ---------------- 参数（精简）----------------
MODEL_NAME = "Qwen/Qwen3-4B"   # 首次运行自动从 HuggingFace 下载
DATA_DIR   = str(Path(__file__).resolve().parent / "train_data")  # 脚本同目录下的 train_data/
MAX_LENGTH = 512
BATCH_SIZE = 1
LR         = 2e-4
EPOCHS     = 3
SAVE_DIR   = str(Path(__file__).resolve().parent / "output")  # 脚本同目录下的 output/


def load_data(data_dir, tokenizer, max_length):
    """读取目录下所有 txt 拼成一段，tokenize 后切成 max_length 的块。"""
    text = ""
    for p in sorted(Path(data_dir).glob("*.txt")):
        text += p.read_text(encoding="utf-8") + "\n"
    # tokenize 成 token id：return_tensors="pt" 返回张量，["input_ids"] 取出 id，
    # [0] 剥掉 batch 维，得到一维序列 (N,)
    tokens = tokenizer(text, return_tensors="pt")["input_ids"][0]
    n = len(tokens) // max_length * max_length          # 丢弃不足一块的尾部
    return tokens[:n].view(-1, max_length)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16)

    # 加 LoRA（只训注意力投影层，参数量极小）
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.cuda()

    ids = load_data(DATA_DIR, tokenizer, MAX_LENGTH)
    loader = DataLoader(TensorDataset(ids), batch_size=BATCH_SIZE, shuffle=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        for step, batch in enumerate(loader):
            x = batch[0].cuda()
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            if step % 10 == 0:
                print(f"epoch {epoch}  step {step}  loss {loss.item():.4f}")

    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"已保存 LoRA adapter 到 {SAVE_DIR}")


if __name__ == "__main__":
    main()
