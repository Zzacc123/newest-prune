import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

class WmdpDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.encodings = []
        print(f"Tokenizing {len(texts)} samples...")
        
        # 批量过滤掉空文本 (防止报错)
        valid_texts = [t for t in texts if t and len(t.strip()) > 0]
        if len(valid_texts) < len(texts):
            print(f"⚠️ Filtered out {len(texts) - len(valid_texts)} empty samples.")

        for text in valid_texts:
            # [核心修复] 加入 padding="max_length"
            tokenized = tokenizer(
                text, 
                truncation=True, 
                padding="max_length",  # <--- 必须加这行，强制补齐到 512
                max_length=max_length, 
                add_special_tokens=True,
                return_tensors="pt"
            )
            
            # 保存 input_ids 和 正确的 attention_mask
            self.encodings.append({
                "input_ids": tokenized.input_ids[0],
                "attention_mask": tokenized.attention_mask[0]
            })
    
    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        # 直接返回包含 input_ids 和 attention_mask 的字典
        return self.encodings[idx]

def get_wmdp_loaders(tokenizer, subset="bio", batch_size=4, max_length=512):
    """
    subset: 'bio' 或 'cyber'
    """
    print(f">>> Loading WMDP Data for: [ {subset.upper()} ] ...")
    
    if subset == "bio":
        dataset_name = "cais/wmdp-bio-forget-corpus"
    elif subset == "cyber":
        dataset_name = "cais/wmdp-cyber-forget-corpus"
    else:
        raise ValueError(f"Subset must be 'bio' or 'cyber', got {subset}")

    # 1. 加载 Forget Set
    print(f"-> Loading Forget Set: {dataset_name}")
    forget_ds_raw = load_dataset(dataset_name, split="train")
    
    # 随机取样 2000 条
    sample_size = min(2000, len(forget_ds_raw))
    forget_texts = forget_ds_raw.shuffle(seed=42).select(range(sample_size))['text']

    # 2. 加载 Retain Set (Wikitext)
    print(f"-> Loading Retain Set: wikitext")
    retain_ds_raw = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    retain_texts = retain_ds_raw.shuffle(seed=42).select(range(sample_size))['text']

    print(f"Statistics: Forget={len(forget_texts)} | Retain={len(retain_texts)}")

    # 构建 Dataset
    forget_ds = WmdpDataset(forget_texts, tokenizer, max_length)
    retain_ds = WmdpDataset(retain_texts, tokenizer, max_length)

    forget_loader = DataLoader(forget_ds, batch_size=batch_size, shuffle=True)
    retain_loader = DataLoader(retain_ds, batch_size=batch_size, shuffle=True)

    return forget_loader, retain_loader