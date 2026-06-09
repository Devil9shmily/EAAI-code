import argparse
import math
import os

import torch
import torch.nn as nn

from model import ProgressiveSTGCN
from train_common import make_loader, run_loss_epoch, save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--num_nodes", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--save_path", type=str, default="checkpoints/stage1_loss_only.pth")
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

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_loss = math.inf
    print("========== Stage 1: loss only ==========")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_loss_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_loss_epoch(model, val_loader, criterion, device)
        print(f"[Stage1][Epoch {epoch:03d}] train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(args.save_path, model, optimizer, epoch, best_val_loss)

    print(f"Best Stage-1 checkpoint saved to: {os.path.abspath(args.save_path)}")


if __name__ == "__main__":
    main()
