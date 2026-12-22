"""Where data, weights, trained models and run outputs live.

Everything defaults to folders inside this repo (data/, weights/, models/, runs/ - all git-ignored).
Set GANS_ROOT to keep them somewhere else, e.g. GANS_ROOT=/mnt/d/gans.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('GANS_ROOT', REPO))
DATA, WEIGHTS, MODELS, RUNS = ROOT / 'data', ROOT / 'weights', ROOT / 'models', ROOT / 'runs'
FACE2COMICS = DATA / 'face2comics'

YUNET = WEIGHTS / 'face_detection_yunet_2023mar.onnx'   # OpenCV Zoo face detector (5 landmarks)
LBF = WEIGHTS / 'lbfmodel.yaml'                         # OpenCV facemark LBF (68 landmarks)
VGG16 = WEIGHTS / 'vgg16.pt'                            # StyleGAN2-ADA LPIPS VGG16 (perceptual loss)
