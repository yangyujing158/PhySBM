import math
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class NodeWiseTemporalEncoder(nn.Module):
    """Shared nodewise temporal MLP."""
    def __init__(self, steps, hidden_dim=16, mode="mlp"):
        super().__init__()
        if mode.lower() != "mlp":
            raise ValueError("Only the published MLP configuration is supported.")
        self.steps = steps
        self.hidden_dim = hidden_dim
        self.mode = mode.lower()
        self.net = nn.Sequential(nn.Linear(steps, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, 1))

    def forward(self, x_seq):
        x_node = x_seq.permute(0, 2, 1).contiguous()
        return self.net(x_node).squeeze(-1)


class NodeWiseResponse(nn.Module):
    """Shared nodewise response MLP."""
    def __init__(self, hidden_dim=32, mode="mlp"):
        super().__init__()
        if mode.lower() != "mlp":
            raise ValueError("Only the published MLP configuration is supported.")
        self.mode = mode.lower()
        self.net = nn.Sequential(nn.Linear(2, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, 1))

    def forward(self, z, x_t):
        response_input = torch.stack([z, x_t], dim=-1)
        return self.net(response_input).squeeze(-1)


class ANN_MOU_INFORMED_NPI(nn.Module):
    """MOU-structured surrogate brain: x_next = x + dt*(-lambda*x + r + bias).

    C_phi[target, source] is an internal propagation matrix, not final EC.
    EC is inferred by the function in perturbation.py.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        steps=3,
        temporal_mode="mlp",
        response_mode="mlp",
        hidden_temporal=16,
        hidden_response=32,
        dt=1.0,
        init_decay=0.2,
        c_init_scale=0.01,
        c_nonnegative=False,
        use_bias=True,
        mask=None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.node_num = output_dim
        self.steps = steps
        self.dt = dt
        self.c_nonnegative = c_nonnegative

        if input_dim != output_dim * steps:
            raise ValueError(
                f"input_dim should be output_dim * steps, "
                f"but got input_dim={input_dim}, "
                f"output_dim={output_dim}, steps={steps}"
            )

        # h_eta：节点级时间编码器
        self.h_eta = NodeWiseTemporalEncoder(
            steps=steps,
            hidden_dim=hidden_temporal,
            mode=temporal_mode,
        )

        # C_phi：跨脑区传播矩阵
        # 方向约定:
        # C_phi[target, source]
        # 即 C_phi[i, k] 表示 source k -> target i 的传播参数
        if c_nonnegative or not use_bias or mask is not None:
            raise ValueError("Only the formal signed, unmasked, biased model is supported.")
        self.C_raw = nn.Parameter(torch.randn(output_dim, output_dim) * c_init_scale)

        # Lambda：自身衰减参数，要求为正
        inv_softplus = math.log(math.exp(init_decay) - 1.0)

        self.log_lambda = nn.Parameter(
            torch.full((output_dim,), float(inv_softplus))
        )

        # g_theta：节点级响应函数
        self.g_theta = NodeWiseResponse(
            hidden_dim=hidden_response,
            mode=response_mode,
        )

        # 区域偏置项，类似 MOU 里的外部输入 e_i
        self.bias = nn.Parameter(torch.zeros(output_dim))

        # 去掉自连接
        offdiag = torch.ones(output_dim, output_dim) - torch.eye(output_dim)
        self.register_buffer("offdiag", offdiag)

        # Retain the original all-ones buffer for checkpoint compatibility.
        self.register_buffer("mask", torch.ones(output_dim, output_dim))

        self.to(device)

    def positive_lambda(self):
        """
        保证 lambda_i > 0
        """
        return F.softplus(self.log_lambda) + 1e-6

    def C_matrix(self):
        """
        返回真正参与传播的 C_phi。

        C_phi[target, source]
        """

        C = self.C_raw

        # 去掉自连接，并使用 mask 约束
        C = C * self.offdiag * self.mask

        return C

    def forward(self, x, return_aux=False):
        """
        输入:
            x: [B, steps*N] 或 [steps*N]

        输出:
            pred: [B, N] 或 [N]
        """

        single_input = False

        if x.dim() == 1:
            x = x.unsqueeze(0)
            single_input = True

        B = x.shape[0]
        N = self.node_num

        # [B, steps*N] -> [B, steps, N]
        x_seq = x.view(B, self.steps, N)

        # 当前时刻 x_t
        x_t = x_seq[:, -1, :]  # [B, N]

        # 1. h_eta：提取每个脑区自己的时间动态特征
        h = self.h_eta(x_seq)  # [B, N]

        # 2. C_phi：跨脑区传播
        C = self.C_matrix()  # [target, source]

        # z_i = sum_k C[i,k] * h_k
        # h: [B, source]
        # C.T: [source, target]
        # z: [B, target]
        z = h @ C.T

        # 3. g_theta：传播后的节点响应
        r = self.g_theta(z, x_t)  # [B, N]

        # 4. MOU 自身衰减
        lam = self.positive_lambda()  # [N]
        decay = -lam * x_t

        # 5. 状态更新
        dx = decay + r + self.bias

        pred = x_t + self.dt * dx

        if single_input:
            pred = pred.squeeze(0)

        if return_aux:
            aux = {
                "h": h,
                "C": C,
                "z": z,
                "r": r,
                "lambda": lam,
                "decay": decay,
                "dx": dx,
            }
            return pred, aux

        return pred


def get_internal_C(model):
    """
    获取 MOU-informed NPI 的内部传播矩阵 C_phi。

    注意:
        C_phi 不是最终 EC。
        Final EC is estimated by perturbation.py.
    """

    if not hasattr(model, "C_matrix"):
        raise ValueError("This model does not have C_matrix().")

    C = model.C_matrix().detach().cpu().numpy()

    return C

PhySBM = ANN_MOU_INFORMED_NPI
