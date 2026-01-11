import argparse
import os
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# 引入修复后的 loader
from data_loader_wmdp import get_wmdp_loaders
# 核心工具
from model_utils import ActivationTracker, prune_llama_layer
from pareto_core import get_pareto_front

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    # 这里的 default 可以是 bio，但在运行时我们会指定
    parser.add_argument("--subset", type=str, required=True, choices=["bio", "cyber"], help="Target domain to forget")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--target_layers", nargs="*", type=int, default=None)
    
    # 剪枝超参
    parser.add_argument("--global_pruning_ratio", type=float, default=0.05)
    parser.add_argument("--retain_safety_threshold", type=float, default=0.5)

    args = parser.parse_args()

    print(f"Loading Model: {args.model_path}")
    print(f"Target Subset: {args.subset}")

    # Zephyr/Mistral 推荐 use_fast=True
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    model.eval()

    # 加载数据
    forget_loader, retain_loader = get_wmdp_loaders(
        tokenizer, 
        subset=args.subset,
        batch_size=args.batch_size, 
        max_length=args.max_length
    )

    tracker = ActivationTracker(model, model.device)

    # 1. Scan Forget
    print(f"Scanning Forget Set ({args.subset})...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for batch in tqdm(forget_loader):
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    forget_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.activations.clear()
    tracker.remove_hooks()

    # 2. Scan Retain
    print(f"Scanning Retain Set (Wikitext)...")
    tracker.register_hooks(target_layers=args.target_layers)
    with torch.no_grad():
        for batch in tqdm(retain_loader):
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            model(**inputs)
    retain_stats = {k: v.clone() for k, v in tracker.activations.items()}
    tracker.remove_hooks()
    
    # 3. Pareto Optimization
    print("="*60)
    print(f"Starting Pareto Pruning for WMDP-{args.subset.upper()}")
    print("="*60)
    
    global_candidates = []
    sorted_layer_names = sorted(forget_stats.keys(), key=lambda x: int(x.split("_")[1]))
    total_neurons_counted = 0 

    for layer_name in tqdm(sorted_layer_names):
        layer_idx = int(layer_name.split("_")[1])
        if layer_idx < 5: continue 

        f_vals = forget_stats[layer_name].to(torch.float32).numpy()
        r_vals = retain_stats[layer_name].to(torch.float32).numpy()
        total_neurons_counted += len(f_vals)

        # Normalize
        z_f = (f_vals - np.mean(f_vals)) / (np.std(f_vals) + 1e-8)
        z_r = (r_vals - np.mean(r_vals)) / (np.std(r_vals) + 1e-8)
        
        # Filter
        mask = (z_r <= args.retain_safety_threshold) & (z_f > -1.0)
        for idx in np.where(mask)[0]:
            global_candidates.append({
                'layer': layer_idx, 'neuron_idx': idx, 
                'z_f': z_f[idx], 'z_r': z_r[idx]
            })
            
    print(f"Candidates Pool: {len(global_candidates)}")
    if len(global_candidates) == 0: return

    all_z_f = np.array([item['z_f'] for item in global_candidates])
    all_z_r = np.array([item['z_r'] for item in global_candidates])
    
    pruning_budget = int(total_neurons_counted * args.global_pruning_ratio)
    print(f"Pruning Budget: {pruning_budget}")

    final_indices = []
    current_pool = np.arange(len(global_candidates))
    
    pbar = tqdm(total=pruning_budget, desc="Pareto Selection")
    while len(final_indices) < pruning_budget and len(current_pool) > 0:
        local_front = get_pareto_front(all_z_f[current_pool], all_z_r[current_pool])
        global_front = current_pool[local_front]
        
        needed = pruning_budget - len(final_indices)
        if len(global_front) <= needed:
            final_indices.extend(global_front)
            pbar.update(len(global_front))
            mask = np.ones(len(current_pool), dtype=bool)
            mask[local_front] = False
            current_pool = current_pool[mask]
        else:
            scores = all_z_f[global_front] - all_z_r[global_front]
            top_k = np.argsort(scores)[::-1][:needed]
            final_indices.extend(global_front[top_k])
            pbar.update(len(top_k))
            break
    pbar.close()

    # 4. Apply Pruning
    layer_map = defaultdict(list)
    for g_idx in final_indices:
        item = global_candidates[g_idx]
        layer_map[item['layer']].append(item['neuron_idx'])
        
    for layer_name in sorted_layer_names:
        l_idx = int(layer_name.split("_")[1])
        if layer_map[l_idx]:
            prune_llama_layer(model, l_idx, layer_map[l_idx])
            
    print(f"Saving pruned model to: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")

if __name__ == "__main__":
    main()