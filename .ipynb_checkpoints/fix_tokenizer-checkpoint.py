import os
from huggingface_hub import hf_hub_download

# 这是你截图里的那个只有权重的目录
local_dir = "/root/autodl-tmp/models/muse_books_target"


# 我们从这个公开仓库借用 Tokenizer（完全兼容 Llama-2）
repo_id = "NousResearch/Llama-2-7b-hf"

# 缺失的那几个关键文件
files_to_download = [
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json"
]

print(f"正在为 {local_dir} 补全 Tokenizer 文件...")

for filename in files_to_download:
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=local_dir,
            local_dir_use_symlinks=False # 强制下载实体文件
        )
        print(f"✅ 成功下载: {filename}")
    except Exception as e:
        print(f"❌ 下载 {filename} 失败: {e}")

print("------------------------------------------------")
print("修复完成！现在你可以重新运行剪枝命令了。")