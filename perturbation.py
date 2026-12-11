from typing import Tuple
import numpy as np
import torch
import torch.nn as nn

@torch.no_grad()
def model_EC_npi_perturbation_raw(
    model: nn.Module,
    input_X: np.ndarray,
    steps: int,
    node_num: int,
    batch_size_ec: int = 256,
    source_chunk: int = 16,
    perturb_std_factor: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    原始NPI扰动方式：
      delta_i = perturb_std_factor * std(x_t_i)
      EC[i, j] = mean_t( f_j(x_t + delta_i e_i) - f_j(x_t) )
    注意：不除以delta；只扰动输入窗口最后一个时间点x_t；返回 EC[source, target]。
    """
    model.eval()
    X_np = np.asarray(input_X, dtype=np.float32)
    last_block = X_np[:, (steps - 1) * node_num : steps * node_num]
    delta = perturb_std_factor * np.std(last_block, axis=0, ddof=0)
    delta = np.asarray(delta, dtype=np.float32)
    # 如果某个ROI标准差异常接近0，退回到全局中位数，避免delta=0造成空扰动
    med = float(np.median(delta[np.isfinite(delta) & (delta > 1e-8)])) if np.any(delta > 1e-8) else perturb_std_factor
    delta[~np.isfinite(delta) | (delta <= 1e-8)] = med

    device = next(model.parameters()).device
    EC_sum = np.zeros((node_num, node_num), dtype=np.float64)
    total_samples = X_np.shape[0]

    for start in range(0, total_samples, batch_size_ec):
        X = torch.as_tensor(X_np[start : start + batch_size_ec], dtype=torch.float32, device=device)
        B = X.shape[0]
        y0 = model(X)  # [B, N]

        for s0 in range(0, node_num, source_chunk):
            s1 = min(s0 + source_chunk, node_num)
            k = s1 - s0
            X_rep = X.repeat(k, 1)  # [k*B, steps*N]
            for local, src in enumerate(range(s0, s1)):
                row_start = local * B
                row_end = (local + 1) * B
                col = (steps - 1) * node_num + src
                X_rep[row_start:row_end, col] += float(delta[src])

            y1 = model(X_rep).view(k, B, node_num)
            diff = y1 - y0.unsqueeze(0)
            EC_sum[s0:s1, :] += diff.detach().cpu().numpy().sum(axis=1)

    EC = (EC_sum / max(total_samples, 1)).astype(np.float32)
    np.fill_diagonal(EC, 0.0)
    return EC, delta
