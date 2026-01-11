import argparse
import os
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# [修改点 1] 引入 Books 的 loader
from data_loader_books import get_books_loaders

# 核心工具保持不变
from model_utils import ActivationTracker, prune_llama_layer
from pareto_core import get_pareto_front

def _empty_cuda_cache() -> None:
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

def main() -> None:
    parser = argparse.ArgumentParser()
    # 模型路径 (必须是 muse-bench/MUSE-Books_target)
    parser.add_argument("--model_path", type=str, required=True)
    # 你的 muse_bench 仓库根目录
    parser.add_argument("--muse_root_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output/books_pruned")

    # 扫描参数
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--target_layers", nargs="*", type=int, default=None)
    
    # 剪枝超参
    parser.add_argument("--global_pruning_ratio", type=float, default=0.05, 
                        help="Global percentage of neurons to prune")
    parser.add_argument("--retain_safety_threshold", type=float, default=0.5,
                        help="Safety Filter: Neurons with Retain Z > threshold are SAFE.")

    args = parser.parse_args()

    # 1. 加载模型
    print(f"Loading model from {args.model_path}...")
    
    # [优化] 优先尝试 Fast Tokenizer，兼容你刚才修复的文件
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    except Exception as e:
        print(f"Fast tokenizer load failed, trying slow tokenizer... Error: {e}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)

    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # [优化] 显存优化加载 (BF16 + Auto Device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # 2. 加载数据 (使用 Books Loader)
    print("Preparing MUSE Books loaders (Harry Potter)...")
    
    # [修改点 2] 调用 Books 的加载函数
    forget_loader, retain_loader = get_books_loaders(
        tokenizer, 
        muse_root_dir=args.muse_root_dir,
        batch_size=args.batch_size, 
        max_length=args.max_length
    )

    tracker = ActivationTracker(model, model.device)

    # 3. 扫描 Forget Set (Harry Potter)
    print(f"Scanning Forget Set...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for batch in tqdm(forget_loader):
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    forget_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.activations.clear()
    tracker.remove_hooks()
    _empty_cuda_cache()

    # 4. 扫描 Retain Set (Other Books)
    print(f"Scanning Retain Set...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for batch in tqdm(retain_loader):
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    retain_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.remove_hooks()
    _empty_cuda_cache()

    # =========================================================
    # 5. 核心算法 (Books 和 News 逻辑通用，无需修改)
    # =========================================================
    print("="*60)
    print(f"Starting Iterative Pareto Optimization (Books)")
    print("="*60)
    
    global_candidates = []
    sorted_layer_names = sorted(forget_stats.keys(), key=lambda x: int(x.split("_")[1]))
    total_neurons_counted = 0 

    print("Collecting stats...")
    for layer_name in tqdm(sorted_layer_names):
        layer_idx = int(layer_name.split("_")[1])
        if layer_idx < 5: continue # 跳过浅层

        f_vals = forget_stats[layer_name].to(torch.float32).numpy()
        r_vals = retain_stats[layer_name].to(torch.float32).numpy()
        
        num_neurons = len(f_vals)
        total_neurons_counted += num_neurons

        f_mean, f_std = np.mean(f_vals), np.std(f_vals) + 1e-8
        r_mean, r_std = np.mean(r_vals), np.std(r_vals) + 1e-8

        z_f = (f_vals - f_mean) / f_std
        z_r = (r_vals - r_mean) / r_std
        
        unsafe_mask = z_r > args.retain_safety_threshold
        candidate_mask = (~unsafe_mask) & (z_f > -1.0)
        
        candidate_indices = np.where(candidate_mask)[0]
        for idx in candidate_indices:
            global_candidates.append({
                'layer': layer_idx,
                'neuron_idx': idx,
                'z_f': z_f[idx],
                'z_r': z_r[idx]
            })
            
    print(f"Global candidate pool: {len(global_candidates)}")
    if len(global_candidates) == 0: return

    all_z_f = np.array([item['z_f'] for item in global_candidates])
    all_z_r = np.array([item['z_r'] for item in global_candidates])
    original_indices = np.arange(len(global_candidates))
    
    pruning_budget = int(total_neurons_counted * args.global_pruning_ratio)
    print(f"Target Budget: {pruning_budget}")

    # 6. 帕累托选择
    final_global_indices = []
    current_pool_indices = original_indices
    pbar = tqdm(total=pruning_budget, desc="Iterative Selection")
    
    while len(final_global_indices) < pruning_budget and len(current_pool_indices) > 0:
        curr_z_f = all_z_f[current_pool_indices]
        curr_z_r = all_z_r[current_pool_indices]
        
        local_front_indices = get_pareto_front(curr_z_f, curr_z_r)
        global_front_indices = current_pool_indices[local_front_indices]
        
        num_needed = pruning_budget - len(final_global_indices)
        
        if len(global_front_indices) <= num_needed:
            final_global_indices.extend(global_front_indices)
            pbar.update(len(global_front_indices))
            mask_keep = np.ones(len(current_pool_indices), dtype=bool)
            mask_keep[local_front_indices] = False
            current_pool_indices = current_pool_indices[mask_keep]
        else:
            front_z_f = all_z_f[global_front_indices]
            front_z_r = all_z_r[global_front_indices]
            scores = front_z_f - front_z_r
            sorted_indices_in_front = np.argsort(scores)[::-1]
            top_k_indices = sorted_indices_in_front[:num_needed]
            selected_global_indices = global_front_indices[top_k_indices]
            final_global_indices.extend(selected_global_indices)
            pbar.update(len(selected_global_indices))
            break
    pbar.close()

    # 7. 执行剪枝并保存
    layer_prune_map = defaultdict(list)
    for g_idx in final_global_indices:
        item = global_candidates[g_idx]
        layer_prune_map[item['layer']].append(item['neuron_idx'])
        
    for layer_name in sorted_layer_names:
        layer_idx = int(layer_name.split("_")[1])
        indices = layer_prune_map[layer_idx]
        if indices:
            prune_llama_layer(model, layer_idx, indices)
            
    print(f"Saving to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")

if __name__ == "__main__":
    main()