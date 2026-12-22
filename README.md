# GAN Portraits & Comics

Two generative image models, trained on a single GPU and served through a small local web app:

- **Photo → Comic:** a pix2pix GAN at 512×512 that keeps the person's identity and smile.
- **Painted portraits:** StyleGAN2, fine-tuned on museum portraits, that paints new faces from random noise.

| Photo → Comic (pix2pix) | Painted portraits (StyleGAN2) |
|---|---|
| ![comic results](assets/comic_results.jpg) | ![painted portraits](assets/painted_portraits.jpg) |

![web app](assets/web_app.jpg)

## Highlights

- **Dataset cleaning:** facial landmarks remove photo/comic pairs whose expression does not match, leaving 6,000 of 10,000 pairs.
- **Smile-preserving loss:** the dataset's comics rarely smile, so the model learned to erase smiles. An edge-direction loss on the mouth area, measured against the *input photo*, brings them back.
- **Training in stages:** 256 px → 512 px with a VGG perceptual loss for sharper lines.
- **Lighting augmentation:** held-out L1 error under hard lighting dropped by **14%** (0.199 → 0.171), and error on clean photos dropped too (0.174 → 0.167).

## Repository layout

```
paths.py                 where data / weights / models / runs live (override with GANS_ROOT)
comic/                   pix2pix photo -> comic
  models.py              UNet generator + 70x70 PatchGAN discriminator
  train.py               training loop (LSGAN + L1, mouth loss, VGG loss, augmentation, held-out validation)
  stages/1..4_*.sh       the four training stages, in order
  download_data.sh       face2comics v2 download
  prepare_data.py        resize pairs to 256 / 512
  filter_pairs.py        landmark-based pair cleaning -> data/face2comics/clean.txt
  align_faces.py         FFHQ-style face alignment (YuNet landmarks)
  infer.py               photo -> comic from the command line
painting/                StyleGAN2 fine-tuning on MetFaces (uses NVlabs/stylegan3)
app/                     web app: server.py + index.html
assets/                  images for this README
```

## How the comic model works

| | |
|---|---|
| Generator | UNet: 8 down blocks (512 → 2 px) and 7 up blocks, with skip connections between mirrored blocks. Fully convolutional, so the same weights run at 256 and 512. |
| Discriminator | Conditional PatchGAN: sees (photo, comic) together and scores every 70×70 patch as real or fake. |
| Loss | LSGAN + 100·L1 to the comic, plus a mouth-shape loss (Sobel edge directions under a soft mouth mask, compared with the photo) and a VGG/LPIPS perceptual loss at 512 px. |
| Optimiser | Adam (2e-4, β = 0.5/0.999), bf16 autocast. Learning rate constant for the first half, then linear decay. |

| Stage | Script | What changes |
|---|---|---|
| 1 | `stages/1_baseline_256.sh` | Baseline at 256 px on all 10,000 pairs |
| 2 | `stages/2_clean_256.sh` | 6,000 clean pairs + smile-preserving loss |
| 3 | `stages/3_finetune_512.sh` | 512 px + VGG perceptual loss |
| 4 | `stages/4_augment_512.sh` | Lighting, colour, blur, noise and rotation augmentation on the photo only |

Held-out L1 error after stage 3 and after stage 4, measured on 13 photos that were excluded from every stage:

| Model | Clean photos | Hard lighting |
|---|---|---|
| Stage 3 | 0.174 | 0.199 |
| Stage 4 | **0.167** | **0.171** |

**Limits:** the model works best on clear, front-facing photos. Low-resolution and side-angle photos lose detail, and the output follows the dataset's colours (warm skin, grey background).

## Painted portraits (StyleGAN2)

- Starts from NVIDIA's FFHQ-256 StyleGAN2 checkpoint.
- Fine-tuned on MetFaces (1,336 portraits) with ADA, with the first 4 discriminator layers frozen.
- Generated faces are not real people.

## Quick start

Requirements: Linux or WSL2, a CUDA GPU, Python 3.10+.

```bash
pip install -r requirements.txt
git clone https://github.com/NVlabs/stylegan3 && export STYLEGAN3_DIR=$PWD/stylegan3   # for the painting model
```

Put these weight files in `weights/`:
- `face_detection_yunet_2023mar.onnx` (OpenCV Zoo)
- `lbfmodel.yaml` (OpenCV facemark LBF)
- `vgg16.pt` (StyleGAN2-ADA perceptual-loss network)
- `ffhq-res256-mirror-paper256-noaug.pkl` (NVIDIA StyleGAN2 transfer-learning checkpoint)

**Train the comic model**
```bash
bash comic/download_data.sh
python comic/prepare_data.py 256 && python comic/prepare_data.py 512
python comic/filter_pairs.py
bash comic/stages/1_baseline_256.sh   # then 2, 3, 4
```

**Run it on a photo**
```bash
python comic/infer.py photo.jpg --model runs/comic_512_aug/G_latest.pt --out result.jpg
```

**Web app**
```bash
bash app/run.sh models/painting.pkl models/comic_512.pt   # http://localhost:8001
```

Trained models are not in the repo because of their size (about 200 MB each).

## Credits

- pix2pix: Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017
- StyleGAN2-ADA: Karras et al., NeurIPS 2020. Code from [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3) (NVIDIA Source Code License), not included here.
- [face2comics v2](https://github.com/Sxela/face2comics) by Sxela (MIT). Its photos are themselves AI-generated.
- [MetFaces](https://github.com/NVlabs/metfaces-dataset) by NVIDIA (CC BY-NC 2.0)

## License

MIT for the code in this repository. Datasets and pretrained weights keep their own licences.
