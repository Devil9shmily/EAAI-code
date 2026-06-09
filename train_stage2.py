import argparse
import os

import torch
import torch.nn as nn

from model import ProgressiveSTGCN
from train_common import evaluate_metrics, make_loader, run_loss_epoch, save_checkpoint, torch_load


def load_stage1_weights(model, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {checkpoint_path}")

    checkpoint = torch_load(checkpoint_path)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)

    print(f"Loaded Stage-1 checkpoint: {os.path.abspath(checkpoint_path)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--stage1_checkpoint", type=str, default="checkpoints/stage1_loss_only.pth")
    parser.add_argument("--num_nodes", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--save_path", type=str, default="checkpoints/stage2_best_f1.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(args.data_root, "train", args.batch_size, args.num_nodes, True)
    val_loader = make_loader(args.data_root, "val", args.batch_size, args.num_nodes, False)

    sample_x, _ = train_loader.dataset[0]
    model = ProgressiveSTGCN(
        in_channels=sample_x.size(0),
        base_channels=args.base_channels,
        num_classes=1,
        num_nodes=args.num_nodes,
    ).to(device)
    load_stage1_weights(model, args.stage1_checkpoint)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1 = -1.0
    print("========== Stage 2: metrics ==========")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_loss_epoch(model, train_loader, criterion, device, optimizer)
        metrics = evaluate_metrics(model, val_loader, criterion, device)
        print(
            f"[Stage2][Epoch {epoch:03d}] train_loss={train_loss:.6f} "
            f"val_loss={metrics['loss']:.6f} "
            f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
            f"accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"auc={metrics['auc']:.4f}"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            save_checkpoint(args.save_path, model, optimizer, epoch, best_f1)

    try:
        test_loader = make_loader(args.data_root, "test", args.batch_size, args.num_nodes, False)
    except FileNotFoundError:
        print(f"Best Stage-2 checkpoint saved to: {os.path.abspath(args.save_path)}")
        print("No test split found. Finished after validation.")
        return

    checkpoint = torch_load(args.save_path)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate_metrics(model, test_loader, criterion, device)

    print("========== Final Test ==========")
    print(
        f"loss={metrics['loss']:.6f} precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} accuracy={metrics['accuracy']:.4f} "
        f"f1={metrics['f1']:.4f} auc={metrics['auc']:.4f}"
    )
    print(f"Best Stage-2 checkpoint saved to: {os.path.abspath(args.save_path)}")


if __name__ == "__main__":
    main()
