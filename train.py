"""
pix2pix cGAN — Training Script
Run: python src/train.py
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from model import Generator, Discriminator
from dataset import Pix2PixDataset


def get_args():
    p = argparse.ArgumentParser(description="pix2pix cGAN Training")
    p.add_argument("--data_dir",     default="dataset/train")
    p.add_argument("--val_dir",      default="dataset/val")
    p.add_argument("--checkpoint",   default="checkpoints")
    p.add_argument("--results",      default="results")
    p.add_argument("--epochs",       type=int,   default=200)
    p.add_argument("--batch_size",   type=int,   default=8)
    p.add_argument("--lr",           type=float, default=2e-4)
    p.add_argument("--lambda_l1",    type=float, default=100.0)
    p.add_argument("--image_size",   type=int,   default=256)
    p.add_argument("--save_every",   type=int,   default=10)
    p.add_argument("--sample_every", type=int,   default=5)
    return p.parse_args()


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    if isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)) and m.weight is not None:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)


def train():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(args.checkpoint, exist_ok=True)
    os.makedirs(args.results,    exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    train_ds = Pix2PixDataset(args.data_dir, args.image_size, augment=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=0, pin_memory=False)  # Fixed for Windows!

    val_ds = Pix2PixDataset(args.val_dir, args.image_size, augment=False)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False,
                        num_workers=0, pin_memory=False)   # Fixed for Windows!

    # ── Models ──────────────────────────────────────────────────────────────
    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    # ── Losses & Optimisers ─────────────────────────────────────────────────
    bce   = nn.BCEWithLogitsLoss()
    l1    = nn.L1Loss()
    opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # ── Training Loop ────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        g_loss_total = d_loss_total = 0.0

        loop = tqdm(train_dl, desc=f"Epoch [{epoch}/{args.epochs}]", leave=False)
        for input_img, real_img in loop:
            input_img = input_img.to(device)
            real_img  = real_img.to(device)

            # Train Discriminator
            fake_img    = G(input_img)
            D_real      = D(input_img, real_img)
            D_fake      = D(input_img, fake_img.detach())
            d_real_loss = bce(D_real, torch.ones_like(D_real))
            d_fake_loss = bce(D_fake, torch.zeros_like(D_fake))
            d_loss      = (d_real_loss + d_fake_loss) / 2

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # Train Generator
            D_fake_for_G = D(input_img, fake_img)
            g_adv  = bce(D_fake_for_G, torch.ones_like(D_fake_for_G))
            g_l1   = l1(fake_img, real_img) * args.lambda_l1
            g_loss = g_adv + g_l1

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            g_loss_total += g_loss.item()
            d_loss_total += d_loss.item()
            loop.set_postfix(G=f"{g_loss.item():.3f}", D=f"{d_loss.item():.3f}")

        print(f"Epoch {epoch:>3}/{args.epochs}  |  "
              f"G_loss: {g_loss_total/len(train_dl):.4f}  |  "
              f"D_loss: {d_loss_total/len(train_dl):.4f}")

        # Save sample images
        if epoch % args.sample_every == 0:
            G.eval()
            with torch.no_grad():
                inp, real = next(iter(val_dl))
                inp  = inp.to(device)
                fake = G(inp)
                grid = torch.cat([inp, fake, real.to(device)], dim=3)
                save_image(grid * 0.5 + 0.5,
                           os.path.join(args.results, f"epoch_{epoch:04d}.png"))
            print(f"  📸 Sample saved: results/epoch_{epoch:04d}.png")

        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save(G.state_dict(), os.path.join(args.checkpoint, f"G_epoch_{epoch}.pth"))
            torch.save(D.state_dict(), os.path.join(args.checkpoint, f"D_epoch_{epoch}.pth"))
            print(f"  ✓ Checkpoint saved at epoch {epoch}")

    torch.save(G.state_dict(), os.path.join(args.checkpoint, "G_final.pth"))
    torch.save(D.state_dict(), os.path.join(args.checkpoint, "D_final.pth"))
    print("Training complete! Final models saved.")


if __name__ == "__main__":
    train()