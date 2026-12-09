"""Qwen3-4B-Instruct SFT：手写训练循环（不用 Trainer）。

LoRA 微调 + completion-only loss（只对回答算 loss）+ NEFTune 噪声（正则化，alpha=0 关闭）。
"""
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# ---- 训练配置（按需改）----
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"                                        # 基座模型名
DATA_FILE = str(Path(__file__).resolve().parent / "data" / "sft_data.json")      # 训练数据（jsonl）
MAX_LENGTH = 512                                                                   # 单样本最大 token 数，超长截断
LR = 2e-4                                                                          # 学习率（LoRA 常用 1e-4~3e-4）
EPOCHS = 10                                                                        # 训练轮数
NEFTUNE_ALPHA = 10                                                                 # NEFTune 噪声强度，0 关闭
SAVE_DIR = str(Path(__file__).resolve().parent / "output")                        # adapter 保存目录


def build_samples(data_file, tokenizer, max_length):
    """把 jsonl 的 {query, answer} 逐行变成 (input_ids, labels) 列表。

    labels 中 prompt 位置为 -100（HF loss 自动跳过），只对 answer 算 loss。
    """
    samples = []
    with open(data_file, encoding="utf8") as f:
        for line in f:
            item = json.loads(line)  # 每行一个 {"query", "answer"} JSON
            dialog = [              # 一问一答，chat template 据此拼特殊标记
                {"role": "user", "content": item["query"]},
                {"role": "assistant", "content": item["answer"]},
            ]

            # 取 user 那条 + add_generation_prompt，停在回答开始前（<|im_start|>assistant\n）
            prompt_ids = tokenizer(
                tokenizer.apply_chat_template(
                    dialog[:-1], add_generation_prompt=True, tokenize=False),
                add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(
                dialog[-1]["content"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

            ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            if len(ids) > max_length:                       # 超长截头部、保留尾部的回答
                ids, labels = ids[-max_length:], labels[-max_length:]

            samples.append((torch.tensor(ids), torch.tensor(labels)))
    return samples


def neftune_noise(embeds, alpha):
    """给 embedding 加 NEFTune 均匀噪声（正则化，仅训练时用）。"""
    seq_len, hidden = embeds.shape[1], embeds.shape[2]      # embeds: [batch, seq_len, hidden]
    mag = alpha / (seq_len * hidden) ** 0.5
    return embeds + torch.empty_like(embeds).uniform_(-mag, mag)  # 加 U(-mag, mag) 噪声


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)  # 慢速版，兼容性更稳

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)  # bf16 省显存
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",   # Qwen 系标准 LoRA 目标
                        "gate_proj", "down_proj", "up_proj"],
    ))
    model.print_trainable_parameters()                        # 确认 LoRA 已生效

    device = "cuda" if torch.cuda.is_available() else "cpu"   # CPU 仅作兜底，很慢
    model.to(device)

    samples = build_samples(DATA_FILE, tokenizer, MAX_LENGTH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    embed = model.get_input_embeddings()                      # NEFTune 加噪要用

    model.train()                                             # 训练模式，开启 dropout 等
    for epoch in range(EPOCHS):
        random.shuffle(samples)                               # 每 epoch 打乱，避免顺序偏置
        for step, (ids, labels) in enumerate(samples):
            ids = ids.unsqueeze(0).to(device)                 # 加 batch 维（batch=1）并搬 device
            labels = labels.unsqueeze(0).to(device)

            # 自己转 embedding，才能在中间插入 NEFTune 噪声
            embeds = embed(ids)                               # [1, seq_len, hidden]
            if NEFTUNE_ALPHA:
                embeds = neftune_noise(embeds, NEFTUNE_ALPHA)

            # 前向喂 embedding，labels 中 -100 位置不算 loss
            loss = model(inputs_embeds=embeds, labels=labels).loss
            loss.backward()                                   # 反向 + 更新 + 清梯度
            opt.step()
            opt.zero_grad()

            if step % 10 == 0:                                # 每 10 步打印 loss 观察下降
                print(f"epoch {epoch}  step {step}  loss {loss.item():.4f}")

    model.save_pretrained(SAVE_DIR)                           # 只保存 LoRA adapter，很小
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"已保存 LoRA adapter 到 {SAVE_DIR}")


if __name__ == "__main__":
    main()
