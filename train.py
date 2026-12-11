import random
from typing import Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
import models as NPI
from config import *

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_mse(model: nn.Module, loader: data.DataLoader) -> float:
    model.eval()
    loss_func = nn.MSELoss()
    total_loss = 0.0
    total_num = 0
    with torch.no_grad():
        for X, y in loader:
            X = X.to(NPI.device)
            y = y.to(NPI.device)
            y_hat = model(X)
            loss = loss_func(y_hat, y)
            total_loss += float(loss.detach().cpu()) * y.shape[0]
            total_num += y.shape[0]
    return total_loss / max(total_num, 1)


def build_model() -> nn.Module:
    model = NPI.ANN_MOU_INFORMED_NPI(
        input_dim=using_steps * ROI_num,
        output_dim=ROI_num,
        steps=using_steps,
        temporal_mode="mlp",
        response_mode="mlp",
        hidden_temporal=hidden_temporal,
        hidden_response=hidden_response,
        dt=DT,
        init_decay=INIT_DECAY,
        c_init_scale=0.001,
        c_nonnegative=False,
        use_bias=True,
        mask=None,
    ).to(NPI.device)
    return model


def make_loader(inputs_np: np.ndarray, targets_np: np.ndarray, seed: int, shuffle: bool) -> data.DataLoader:
    inputs_tensor = torch.tensor(inputs_np, dtype=torch.float32)
    targets_tensor = torch.tensor(targets_np, dtype=torch.float32)
    ds = data.TensorDataset(inputs_tensor, targets_tensor)
    generator = torch.Generator().manual_seed(seed)
    return data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        drop_last=False,
    )


def train_one_epoch(model: nn.Module, loader: data.DataLoader, optimizer: torch.optim.Optimizer) -> None:
    model.train()
    loss_func = nn.MSELoss()
    for X, y in loader:
        X = X.to(NPI.device)
        y = y.to(NPI.device)
        optimizer.zero_grad(set_to_none=True)
        y_hat = model(X)
        loss = loss_func(y_hat, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is not finite: {float(loss.detach().cpu())}")
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()


def train_select_best_epoch(
    sub_id: str,
    seed: int,
    train_inputs_np: np.ndarray,
    train_targets_np: np.ndarray,
    test_inputs_np: np.ndarray,
    test_targets_np: np.ndarray,
) -> Tuple[int, float, List[dict]]:
    """使用90/10划分训练，按最低test MSE选择best_epoch。只返回epoch，不用该模型求最终EC。"""
    set_seed(seed)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)

    train_loader = make_loader(train_inputs_np, train_targets_np, seed=seed, shuffle=True)
    test_loader = make_loader(test_inputs_np, test_targets_np, seed=seed, shuffle=False)

    best_test_loss = np.inf
    best_test_epoch = 1
    rows: List[dict] = []

    for epoch in range(1, num_epochs + 1):
        train_one_epoch(model, train_loader, optimizer)
        train_loss = evaluate_mse(model, train_loader)
        test_loss = evaluate_mse(model, test_loader)

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_test_epoch = epoch

        if epoch == 1 or epoch % 10 == 0 or epoch == num_epochs:
            print(f"[{sub_id} seed {seed}] epoch {epoch}: train={train_loss:.6f}, validation={test_loss:.6f}")

        rows.append({
            "subject": sub_id,
            "seed": seed,
            "stage": "select_best_epoch_90_10",
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "best_test_epoch_so_far": best_test_epoch,
            "best_test_loss_so_far": best_test_loss,
        })

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return int(best_test_epoch), float(best_test_loss), rows


def retrain_full_data(
    sub_id: str,
    seed: int,
    inputs_np: np.ndarray,
    targets_np: np.ndarray,
    best_epoch: int,
) -> Tuple[nn.Module, float, List[dict]]:
    """重新初始化同seed模型，在全部4个run窗口上训练best_epoch轮，用于最终EC。"""
    set_seed(seed)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    full_loader = make_loader(inputs_np, targets_np, seed=seed, shuffle=True)

    rows: List[dict] = []
    full_loss = np.nan
    for epoch in range(1, int(best_epoch) + 1):
        train_one_epoch(model, full_loader, optimizer)
        if epoch == 1 or epoch == best_epoch or epoch % 10 == 0:
            full_loss = evaluate_mse(model, full_loader)
            print(
                f"[{sub_id} seed {seed}] FULL-RERUN epoch {epoch:03d}/{best_epoch:03d} | "
                f"full_loss={full_loss:.6f}"
            )
        rows.append({
            "subject": sub_id,
            "seed": seed,
            "stage": "full_data_retrain",
            "epoch": epoch,
            "full_train_loss": full_loss,
        })

    full_loss = evaluate_mse(model, full_loader)
    return model, float(full_loss), rows
