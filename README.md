# pix2pix cGAN — Image-to-Image Translation

## Folder Structure
```
pix2pix_cgan/
├── dataset/
│   ├── train/          ← training paired images (A|B side-by-side)
│   └── val/            ← validation paired images
├── checkpoints/        ← saved model weights (.pth files)
├── results/            ← output sample images during training
├── src/
│   ├── model.py        ← Generator (U-Net) + Discriminator (PatchGAN)
│   ├── dataset.py      ← Custom PyTorch Dataset loader
│   ├── train.py        ← Training loop
│   └── predict.py      ← Inference / testing
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt
```

## Dataset
- Download from: https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/
- Example datasets: facades, edges2shoes, maps, cityscapes
- Place paired images in `dataset/train/` and `dataset/val/`

## Train
```bash
cd src
python train.py --data_dir ../dataset/train --val_dir ../dataset/val --epochs 200
```

## Predict (after training)
```bash
cd src
python predict.py --input_path your_image.jpg --checkpoint ../checkpoints/G_final.pth
```

## Paper Reference
Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks", CVPR 2017
