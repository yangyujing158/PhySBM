import numpy as np

def reliability_shrink(EC_mean: np.ndarray, EC_std: np.ndarray, lam: float) -> np.ndarray:
    abs_mean = np.abs(EC_mean)
    EC_rel = EC_mean * abs_mean / (abs_mean + lam * EC_std + 1e-12)
    np.fill_diagonal(EC_rel, 0.0)
    return EC_rel.astype(np.float32)

def aggregate_ec(ec_list, lam=0.5):
    ec_array = np.stack(ec_list, axis=0)
    EC_mean = np.mean(ec_array, axis=0).astype(np.float32)
    EC_std = np.std(ec_array, axis=0, ddof=1).astype(np.float32) if ec_array.shape[0] > 1 else np.zeros_like(EC_mean, dtype=np.float32)
    EC_reliable = reliability_shrink(EC_mean, EC_std, lam)
    for matrix in (EC_mean, EC_std, EC_reliable):
        np.fill_diagonal(matrix, 0.0)
    return EC_mean, EC_std, EC_reliable
