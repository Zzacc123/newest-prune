import numpy as np

def get_pareto_front(f_scores: np.ndarray, r_scores: np.ndarray) -> np.ndarray:
    """
    计算帕累托前沿索引。
    目标：Maximize F (越高越好), Minimize R (越低越好).
    
    Args:
        f_scores: 遗忘集 Z-Score
        r_scores: 保留集 Z-Score
    """
    assert f_scores.shape == r_scores.shape
    
    # 问题转换：我们希望 R 越小越好，即 -R 越大越好
    # 这样问题变成了双目标最大化：Maximize F, Maximize (-R)
    neg_r = -r_scores
    
    # 1. 排序
    # 主要关键字：F (降序)
    # 次要关键字：-R (降序，即 R 升序)
    # 这样排序后，我们只需要遍历，看当前的 -R 是否比之前见过的最大 -R 还要大
    sorted_indices = np.lexsort((-neg_r, -f_scores))
    
    pareto_indices = []
    
    # 初始化“目前见过的最好的 R 表现” (即最大的 -R)
    max_neg_r_so_far = -np.inf 
    
    for idx in sorted_indices:
        current_neg_r = neg_r[idx]
        
        # 逻辑：
        # 因为我们是按 F 从大到小遍历的，当前的 F 一定 <= 之前的 F。
        # 如果当前的 R 比之前的任何点都更差（即 R 更大，-R 更小），那它就被“支配”了（F更小，R还更大）。
        # 反之，如果当前的 R 比之前所有点的 R 都好（即 -R > max_neg_r_so_far），
        # 说明它在“保留集低干扰”这个维度上取得了突破，这就是帕累托最优。
        if current_neg_r > max_neg_r_so_far:
            pareto_indices.append(idx)
            max_neg_r_so_far = current_neg_r
            
    return np.array(pareto_indices)