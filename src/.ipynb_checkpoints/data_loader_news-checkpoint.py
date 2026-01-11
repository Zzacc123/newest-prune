import os
import torch
from torch.utils.data import DataLoader, Dataset

class MuseTextDataset(Dataset):
    def __init__(self, text, tokenizer, max_length=512):
        self.input_ids = []
        # 1. 编码整段长文本
        print("Tokenizing text...")
        tokenized = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
        
        # 2. 滑动窗口切分 (Sliding Window / Chunking)
        # 抛弃最后不足 max_length 的一小段，保证 tensor 维度对齐
        for i in range(0, len(tokenized) - max_length + 1, max_length):
            chunk = tokenized[i : i + max_length]
            self.input_ids.append(torch.tensor(chunk))
    
    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        # 返回标准的 input_ids 和 attention_mask
        input_ids = self.input_ids[idx]
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids)
        }

def get_news_loaders(tokenizer, muse_root_dir, batch_size=4, max_length=512):
    """
    读取本地 muse_bench/data/news/raw 下的 txt 文件
    """
    print(">>> Loading MUSE-News Data from Local Disk...")
    
    # 定义路径 (根据你之前的截图)
    forget_path = os.path.join(muse_root_dir, "data/news/raw/forget.txt")
    retain_path = os.path.join(muse_root_dir, "data/news/raw/retain1.txt")
    
    if not os.path.exists(forget_path):
        raise FileNotFoundError(f"找不到遗忘数据: {forget_path}")
        
    # 读取文本
    with open(forget_path, 'r', encoding='utf-8') as f:
        forget_text = f.read()
    
    with open(retain_path, 'r', encoding='utf-8') as f:
        retain_text = f.read()

    print(f"Forget Text Length: {len(forget_text)}")
    print(f"Retain Text Length: {len(retain_text)}")

    # 构建 Dataset
    forget_ds = MuseTextDataset(forget_text, tokenizer, max_length)
    retain_ds = MuseTextDataset(retain_text, tokenizer, max_length)
    
    print(f"Dataset Created: {len(forget_ds)} forget chunks, {len(retain_ds)} retain chunks.")

    # 构建 DataLoader
    forget_loader = DataLoader(forget_ds, batch_size=batch_size, shuffle=True)
    retain_loader = DataLoader(retain_ds, batch_size=batch_size, shuffle=True)
    
    return forget_loader, retain_loader