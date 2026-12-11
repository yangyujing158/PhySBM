ROI_num = 360
using_steps = 3

hidden_temporal = 32
hidden_response = 32

batch_size = 100
train_set_proportion = 0.9

num_epochs = 100
lr = 3e-4
l2 = 1e-4
grad_clip = 5.0

# HCP TR 与衰减初始化
TR_SEC = 0.72
DT = TR_SEC
INIT_DECAY = 0.2 / TR_SEC  # 使 1 - dt*lambda = 0.8，与旧版 dt=1, lambda=0.2 初始保留率一致

# 原始NPI扰动：delta_i = 0.5 * std(x_i)，正向扰动，不除以delta
PERTURB_STD_FACTOR = 0.5
NORMALIZE_BY_DELTA = False
PERTURB_SOURCE_CHUNK = 16
EC_BATCH_SIZE = 256

# 可靠性收缩
RELIABILITY_LAMBDA = 0.5

DROP_FIRST_TP = 30

REQUIRED_RUNS = [
    "REST1_LR",
    "REST1_RL",
    "REST2_LR",
    "REST2_RL",
]

SEED_LIST = [1, 2, 3, 4, 5]
