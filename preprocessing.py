import numpy as np

def multi2one(time_series, steps):
    """
    Split the data into input-output pairs.

    输入:
        time_series: [T, N]
        steps: 使用几个历史时间点

    输出:
        input_X:  [T-steps, steps*N]
        target_Y: [T-steps, N]

    示例:
        steps=3 时:
        input = [x_{t-2}, x_{t-1}, x_t]
        target = x_{t+1}
    """

    n_area = time_series.shape[1]
    n_step = time_series.shape[0]

    input_X = np.zeros((n_step - steps, n_area * steps))
    target_Y = np.zeros((n_step - steps, n_area))

    for i in range(n_step - steps):
        input_X[i] = time_series[i:steps + i].flatten()
        target_Y[i] = time_series[steps + i].flatten()

    return np.array(input_X), np.array(target_Y)


def zscore_ts(time_series, eps=1e-6):
    """
    对每个脑区的时间序列做 z-score。
    建议 fMRI 输入先标准化。
    """

    mean = np.mean(time_series, axis=0, keepdims=True)
    std = np.std(time_series, axis=0, keepdims=True)

    return (time_series - mean) / (std + eps)

def prepare_runs(runs, node_num, steps=3, drop_first=30):
    """Process each run separately; windows never cross run boundaries."""
    signals, inputs, targets = [], [], []
    for run in runs:
        ts = np.asarray(run)
        if ts.ndim != 2 or ts.shape[1] < node_num or ts.shape[0] <= drop_first + steps:
            raise ValueError("Each run must have enough time points and ROI columns.")
        ts = zscore_ts(ts[drop_first:, :node_num])
        if not np.isfinite(ts).all():
            raise ValueError("Input contains non-finite values.")
        x, y = multi2one(ts, steps)
        signals.append(ts)
        inputs.append(x)
        targets.append(y)
    return tuple(np.vstack(v).astype(np.float32) for v in (signals, inputs, targets))
