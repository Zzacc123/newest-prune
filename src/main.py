import argparse
import os
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# 确保这些模块在你的路径中可用
from data_handler import get_loaders
from model_utils import ActivationTracker, prune_llama_layer
from pareto_core import get_pareto_front

def _empty_cuda_cache() -> None:
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="pruned_model_pareto")

    # Dataset params
    parser.add_argument("--forget_name", type=str, required=True)
    parser.add_argument("--retain_names", nargs="+", required=True)
    parser.add_argument("--forget_split", type=str, default="train")
    parser.add_argument("--retain_split", type=str, default="train")
    parser.add_argument("--question_key", type=str, default="question")
    parser.add_argument("--forget_answer_key", type=str, default="answer")
    parser.add_argument("--retain_answer_key", type=str, default="")

    # Scan params
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_batches", type=int, default=-1, help="-1 for all data")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--target_layers", nargs="*", type=int, default=None)
    
    # Pruning params
    # 建议 0.05 (5%) 到 0.10 (10%)
    parser.add_argument("--global_pruning_ratio", type=float, default=0.05, 
                        help="Global percentage of neurons to prune")
    
    # 安全阈值：Retain Z-Score > 0.5 的绝对不剪 (保护模型能力)
    parser.add_argument("--retain_safety_threshold", type=float, default=0.5,
                        help="Safety Filter: Neurons with Retain Z > threshold are SAFE.")

    args = parser.parse_args()

    # 1. Setup
    print(f"Loading model from {args.model_path}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    except:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # 2. Data Loaders
    print("Preparing loaders...")
    retain_key = args.retain_answer_key if args.retain_answer_key else None
    forget_loader, retain_loader = get_loaders(
        tokenizer, args.forget_name, args.retain_names,
        args.forget_split, args.retain_split,
        args.question_key, args.forget_answer_key, retain_key,
        args.batch_size, args.max_length, args.num_workers
    )

    tracker = ActivationTracker(model, model.device)
    scan_all = args.num_batches <= 0
    progress_total = None if scan_all else args.num_batches

    # 3. Scan Forget
    print(f"Scanning Forget Set...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for i, batch in enumerate(tqdm(forget_loader, total=progress_total)):
            if not scan_all and i >= args.num_batches: break
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    forget_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.activations.clear()
    tracker.remove_hooks()
    _empty_cuda_cache()

    # 4. Scan Retain
    print(f"Scanning Retain Set...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for i, batch in enumerate(tqdm(retain_loader, total=progress_total)):
            if not scan_all and i >= args.num_batches: break
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    retain_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.remove_hooks()
    _empty_cuda_cache()

    # 5. Method: Iterative Safety-Constrained Pareto
    print("="*60)
    print(f"Starting Iterative Pareto Optimization")
    print(f"Constraint: Retain Z-Score <= {args.retain_safety_threshold}")
    print("="*60)
    
    global_candidates = []
    # 按层数排序
    sorted_layer_names = sorted(forget_stats.keys(), key=lambda x: int(x.split("_")[1]))
    
    # 统计用于计算 Ratio 的基数 (这里我们只统计了参与筛选的层，或者你可以统计全模型)
    total_neurons_counted = 0 

    print("Collecting stats and normalizing layer-wise...")
    
    for layer_name in tqdm(sorted_layer_names):
        layer_idx = int(layer_name.split("_")[1])
        
        # 【Skip Shallow Layers】前 5 层通常是基础语法，剪了容易崩，跳过
        if layer_idx < 5:
            continue

        f_vals = forget_stats[layer_name].to(torch.float32).numpy()
        r_vals = retain_stats[layer_name].to(torch.float32).numpy()
        
        num_neurons = len(f_vals)
        total_neurons_counted += num_neurons

        # Layer-wise Z-Score Normalization
        f_mean, f_std = np.mean(f_vals), np.std(f_vals) + 1e-8
        r_mean, r_std = np.mean(r_vals), np.std(r_vals) + 1e-8

        z_f = (f_vals - f_mean) / f_std
        z_r = (r_vals - r_mean) / r_std
        
        # --- Safety Filter ---
        # 1. 不剪 Retain 表现很好的 (z_r > threshold)
        # 2. 稍微过滤掉 Forget 表现极差的 (z_f > -1.0) 减少计算量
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
            
    print(f"Global candidate pool size: {len(global_candidates)} (Filtered from Safe Layers)")
    
    if len(global_candidates) == 0:
        print("No candidates found! Threshold might be too strict.")
        return

    # 准备数据进行迭代选择
    all_z_f = np.array([item['z_f'] for item in global_candidates])
    all_z_r = np.array([item['z_r'] for item in global_candidates])
    
    # 记录原始索引
    original_indices = np.arange(len(global_candidates))
    
    # 计算目标剪枝数量
    pruning_budget = int(total_neurons_counted * args.global_pruning_ratio)
    print(f"Target Pruning Budget: {pruning_budget}")

    # =========================================================
    # 6. Iterative Pareto Selection (剥洋葱逻辑)
    # =========================================================
    final_global_indices = []
    current_pool_indices = original_indices # 初始池子包含所有符合安全条件的点
    
    pbar = tqdm(total=pruning_budget, desc="Iterative Selection")
    layer_count = 0
    
    while len(final_global_indices) < pruning_budget and len(current_pool_indices) > 0:
        layer_count += 1
        
        # 提取当前池子的数值
        curr_z_f = all_z_f[current_pool_indices]
        curr_z_r = all_z_r[current_pool_indices]
        
        # 计算当前池子的帕累托前沿 (返回的是相对于 current_pool_indices 的下标)
        local_front_indices = get_pareto_front(curr_z_f, curr_z_r)
        
        # 映射回 global_candidates 的绝对下标
        global_front_indices = current_pool_indices[local_front_indices]
        
        # 还需要多少个？
        num_needed = pruning_budget - len(final_global_indices)
        
        if len(global_front_indices) <= num_needed:
            # 如果这一层前沿全拿走还不够/刚好，那就全拿走
            final_global_indices.extend(global_front_indices)
            pbar.update(len(global_front_indices))
            
            # 从池子中移除已选点
            # 这里的逻辑是：只保留那些不在 local_front_indices 里的点
            mask_keep = np.ones(len(current_pool_indices), dtype=bool)
            mask_keep[local_front_indices] = False
            current_pool_indices = current_pool_indices[mask_keep]
            
        else:
            # 如果这一层前沿太多了，需要在前沿内部进行优选 (Top-K)
            # 优选标准：Score = Z_F - Z_R (遗忘越高越好，保留越低越好)
            front_z_f = all_z_f[global_front_indices]
            front_z_r = all_z_r[global_front_indices]
            
            scores = front_z_f - front_z_r
            # 降序排列
            sorted_indices_in_front = np.argsort(scores)[::-1]
            
            # 截断
            top_k_indices = sorted_indices_in_front[:num_needed]
            selected_global_indices = global_front_indices[top_k_indices]
            
            final_global_indices.extend(selected_global_indices)
            pbar.update(len(selected_global_indices))
            break # 预算已满，结束循环

    pbar.close()
    print(f"\nSelection Finished. Layers Peeled: {layer_count}")
    print(f"Total Neurons Selected: {len(final_global_indices)}")

    # =========================================================
    # 7. Execute Pruning
    # =========================================================
    layer_prune_map = defaultdict(list)
    for g_idx in final_global_indices:
        item = global_candidates[g_idx]
        layer_prune_map[item['layer']].append(item['neuron_idx'])
        
    total_pruned = 0
    for layer_name in sorted_layer_names:
        layer_idx = int(layer_name.split("_")[1])
        indices = layer_prune_map[layer_idx]
        
        if indices:
            prune_llama_layer(model, layer_idx, indices)
            total_pruned += len(indices)
            print(f"Layer {layer_idx}: Pruned {len(indices)} neurons.")
            
    print("-" * 50)
    print(f"Global Pruning Complete. Total Pruned: {total_pruned}")
    print("-" * 50)

    print(f"Saving model to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")

if __name__ == "__main__":
    main()