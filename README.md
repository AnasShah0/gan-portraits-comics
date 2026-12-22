# GAN Portraits & Comics

Two generative image models trained on one local GPU, plus a small web app that runs them.

| Photo → Comic (pix2pix) | Painted portraits (StyleGAN2) |
|---|---|
| ![comic results](assets/comic_results.jpg) | ![painted portraits](assets/painted_portraits.jpg) |

![web app](assets/web_app.jpg)

---

## 1. Photo → Comic (pix2pix, 512×512)

Turns a face photo into a comic-style drawing of the same person.

**Model**
- Generator: UNet with 8 down and 7 up blocks, skip connections, BatchNorm, and dropout in the first 3 up blocks. It is fully convolutional, so the same weights run at 256 and 512.
- Discriminator: 70×70 PatchGAN that sees the input photo and the output together.
- Loss: LSGAN + 100 · L1, Adam (lr 2e-4, β = 0.5, 0.999), bf16 autocast.

**Data:** the [face2comics v2](https://github.com/Sxela/face2comics) paired dataset (10,000 photo/comic pairs, MIT licence).

**Training steps**

1. **Baseline at 256 px:** 40 epochs on all pairs.
2. **Dataset cleaning:** this step uses `filter_pairs.py`. YuNet finds the face and an LBF model places 68 landmarks on it. The script then compares the mouth in each photo with the mouth in its comic (width, opening, corner lift) and keeps the 6,000 most consistent pairs.
3. **Smile-preserving loss:** the comics in the dataset rarely smile, so the model learned to erase smiles. The fix has two parts:
   - an edge-direction (Sobel) loss under a soft mouth mask, comparing the output with the *input photo*;
   - the comic L1 loss weighted down by 80% in the mouth area.
4. **Fine-tuning at 512 px:** adds a VGG/LPIPS perceptual loss for sharper lines.
5. **Lighting augmentation:** random exposure, colour cast, side light, blur, noise and small rotations are applied to the photo only. The comic target stays the same.

**Result:** L1 error on 13 held-out photos (never used in any run):

| Model | Clean photos | Hard lighting |
|---|---|---|
| Before augmentation | 0.174 | 0.199 |
| After augmentation (10 epochs) | **0.167** | **0.171** (−14%) |

**Limits:** it works best on clear, front-facing photos. Low-resolution or side-angle photos lose detail and expression.

## 2. Painted portraits (StyleGAN2)

Generates new museum-style portraits from random noise. None of them are real people.

- Starts from NVIDIA's FFHQ-256 StyleGAN2 checkpoint (`ffhq-res256-mirror-paper256-noaug.pkl`).
- Fine-tuned on MetFaces (1,336 portraits, 256×256) with ADA, with the first 4 discriminator layers frozen.
- Uses the official [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3) code, which is not included here. Run the scripts from that repo's folder.

## 3. Web app

`gen_app.py` is a plain Python HTTP server with one HTML page and two tabs:
- **Generate:** samples a painted portrait and shows how it is built up.
- **Comic my photo:** upload a face photo; it is aligned to 512×512 and the pix2pix model returns the comic in about 0.1 s.

---

## Files (`scripts/`)

| File | Purpose |
|---|---|
| `dl_f2c.sh`, `prep_f2c.sh`, `resize_f2c.py` | Download face2comics and resize it to 256/512 |
| `filter_pairs.py`, `run_filter.sh` | Landmark-based pair cleaning → `clean.txt` |
| `p2p_train.py` | pix2pix training. Configured by env vars: `RES`, `EPOCHS`, `MOUTH_W`, `VGG_W`, `AUG`, `INIT_G`, … |
| `p2p_train.sh`, `p2p_clean.sh`, `p2p_512.sh`, `p2p_aug.sh` | The four training stages above |
| `align_faces.py` | FFHQ-style face alignment (YuNet 5-point landmarks) |
| `infer_comic.py` | Run a trained comic model on any photo |
| `prepare_data.sh`, `train.sh` | StyleGAN2 MetFaces dataset and fine-tuning |
| `gen_app.py`, `gen_app.html`, `gen_app.sh` | Web app |
| `record_live_demo.py` | Headless browser recording of the app (Playwright) |

## Setup

Requirements: Linux or WSL2, a CUDA GPU, and Python 3.10+.

```bash
pip install -r requirements.txt
```

Weights that the code expects in `weights/` (not included):
- `face_detection_yunet_2023mar.onnx` (OpenCV Zoo)
- `lbfmodel.yaml` (OpenCV facemark LBF)
- `vgg16.pt` (from StyleGAN2-ADA, for the perceptual loss)
- `ffhq-res256-mirror-paper256-noaug.pkl` (NVIDIA StyleGAN2 transfer-learning checkpoint)

The paths in the scripts assume the project lives at `/mnt/d/gans`. Change `ROOT` and the paths in the `.sh` files to match your setup.

Trained models are not included because of their size (about 200 MB each).

## Credits

- pix2pix: Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, 2017
- StyleGAN2-ADA: Karras et al., 2020. Code: NVlabs/stylegan3 (NVIDIA Source Code License)
- face2comics dataset by Sxela (MIT). The photos in it are themselves AI-generated.
- MetFaces dataset by NVIDIA (CC BY-NC 2.0)
