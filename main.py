"""Estimate subject-level EC from independent ROI time-series runs."""
import argparse
import json
from pathlib import Path
import csv
import numpy as np
import config as cfg

def load_run(path):
    return np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True,
                        help="Run files in acquisition order; HCP: REST1_LR REST1_RL REST2_LR REST2_RL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subject", default="example")
    parser.add_argument("--tr", type=float, default=cfg.TR_SEC)
    parser.add_argument("--nodes", type=int, default=cfg.ROI_num)
    parser.add_argument("--epochs", type=int, default=cfg.num_epochs)
    parser.add_argument("--drop-first", type=int, default=cfg.DROP_FIRST_TP)
    args = parser.parse_args()
    if args.tr <= 0 or args.nodes < 2 or args.epochs < 1 or args.drop_first < 0:
        parser.error("Invalid TR, node count, epoch count or discarded time points.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty to prevent mixing results.")
    if not args.subject or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.subject):
        parser.error("Invalid subject label.")
    cfg.ROI_num, cfg.num_epochs = args.nodes, args.epochs
    cfg.TR_SEC = cfg.DT = args.tr
    cfg.INIT_DECAY = 0.2 / args.tr
    cfg.DROP_FIRST_TP = args.drop_first
    import torch
    import models
    import train
    from preprocessing import prepare_runs
    from perturbation import model_EC_npi_perturbation_raw
    from reliability import aggregate_ec
    _, x, y = prepare_runs([load_run(p) for p in args.runs], cfg.ROI_num,
                            cfg.using_steps, cfg.DROP_FIRST_TP)
    n = int(cfg.train_set_proportion * len(x))
    if not 0 < n < len(x):
        parser.error("Not enough windows for 90/10 split.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    params = {k:v for k,v in vars(cfg).items() if not k.startswith("_")}
    params.update({"runs": [p.name for p in args.runs], "subject": args.subject,
                   "device": str(models.device), "torch": str(torch.__version__),
                   "numpy": np.__version__, "n_train": n, "n_validation": len(x)-n})
    (out/"config.json").write_text(json.dumps(params, indent=2))
    matrices, summary = [], []
    prefix = f"sub-{args.subject}"
    for seed in cfg.SEED_LIST:
        best, val, rows = train.train_select_best_epoch(args.subject, seed, x[:n], y[:n], x[n:], y[n:])
        model, loss, full_rows = train.retrain_full_data(args.subject, seed, x, y, best)
        ec, delta = model_EC_npi_perturbation_raw(model, x, cfg.using_steps, cfg.ROI_num,
                        cfg.EC_BATCH_SIZE, cfg.PERTURB_SOURCE_CHUNK, cfg.PERTURB_STD_FACTOR)
        c = models.get_internal_C(model)
        np.fill_diagonal(c, 0.0)
        tag = f"{prefix}_seed-{seed}"
        for name, arr in (("EC", ec), ("delta", delta), ("C_phi", c)):
            np.save(out/f"{tag}_{name}.npy", arr)
        torch.save(model.state_dict(), out/f"{tag}_best-epoch-{best}.pt")
        (out/f"{tag}_epochs.json").write_text(json.dumps(rows+full_rows, indent=2))
        summary.append({"seed": seed, "best_epoch": best, "validation_mse": val, "full_mse": loss})
        matrices.append(ec)
        mean, std, reliable = aggregate_ec(matrices, cfg.RELIABILITY_LAMBDA)
        for name, arr in (("EC_mean", mean), ("EC_std", std),
                          (f"EC_reliable_lambda{cfg.RELIABILITY_LAMBDA:g}", reliable)):
            np.save(out/f"{prefix}_{name}.npy", arr)
        (out/"seed_summary.json").write_text(json.dumps(summary, indent=2))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"Completed {len(matrices)} seeds: {out}")

if __name__ == "__main__":
    main()
