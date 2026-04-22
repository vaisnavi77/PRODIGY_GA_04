"""
pix2pix cGAN — Inference Script
Run: python src/predict.py --input_path your_image.jpg
"""

import argparse
import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image
import os

from model import Generator


def load_image(path: str, size: int = 256) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.Resize((size, size), Image.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])
    return transform(img).unsqueeze(0)   # add batch dim


def predict():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path",   required=True,                    help="Path to input image")
    parser.add_argument("--checkpoint",   default="checkpoints/G_final.pth", help="Generator weights")
    parser.add_argument("--output_path",  default="results/output.png",      help="Where to save result")
    parser.add_argument("--image_size",   type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    G = Generator().to(device)
    G.load_state_dict(torch.load(args.checkpoint, map_location=device))
    G.eval()
    print(f"Loaded weights from: {args.checkpoint}")

    # Load input
    input_tensor = load_image(args.input_path, args.image_size).to(device)

    # Translate
    with torch.no_grad():
        output = G(input_tensor)

    # Save
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    save_image(output * 0.5 + 0.5, args.output_path)
    print(f"Output saved to: {args.output_path}")


if __name__ == "__main__":
    predict()
