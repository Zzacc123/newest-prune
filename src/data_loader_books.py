import os
import torch
from torch.utils.data import DataLoader, Dataset

class MuseTextDataset(Dataset):
    def __init__(self, text, tokenizer, max_length=512):
        self.input_ids = []
        print("Tokenizing text (Books)...")
        tokenized = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
        
        # Sliding Window 切分
        for i in range(0, len(tokenized) - max_length + 1, max_length):
            chunk = tokenized[i : i + max_length]
            self.input_ids.append(torch.tensor(chunk))
    
    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        input_ids = self.input_ids[idx]
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids)
        }

def get_books_loaders(tokenizer, muse_root_dir, batch_size=4, max_length=512):
    print(">>> Loading MUSE-Books Data (Harry Potter) ...")
    
    # ================= 关键路径修改 =================
    # 遗忘集: Books 的 raw/forget.txt (通常是哈利波特第一部)
    forget_path = os.path.join(muse_root_dir, "data/books/raw/forget.txt")
    
    # 保留集: Books 的 raw/retain1.txt
    retain_path = os.path.join(muse_root_dir, "data/books/raw/retain1.txt")
    # ===============================================
    
    if not os.path.exists(forget_path):
        raise FileNotFoundError(f"找不到 Books 数据: {forget_path}。请检查 muse_bench/data/books 是否存在。")
        
    with open(forget_path, 'r', encoding='utf-8') as f:
        forget_text = f.read()
    
    with open(retain_path, 'r', encoding='utf-8') as f:
        retain_text = f.read()

    print(f"Forget (HP) Length: {len(forget_text)}")
    print(f"Retain (Other) Length: {len(retain_text)}")

    forget_ds = MuseTextDataset(forget_text, tokenizer, max_length)
    retain_ds = MuseTextDataset(retain_text, tokenizer, max_length)
    
    print(f"Chunks: Forget={len(forget_ds)} | Retain={len(retain_ds)}")

    forget_loader = DataLoader(forget_ds, batch_size=batch_size, shuffle=True)
    retain_loader = DataLoader(retain_ds, batch_size=batch_size, shuffle=True)
    
    return forget_loader, retain_loader