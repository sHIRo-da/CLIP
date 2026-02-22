from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
THUMBS_DIR = DATA_DIR / "thumbs"
INDEX_DIR = DATA_DIR / "index"

# 默认策略：OpenCLIP ViT-B/32
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

# 缩略图尺寸
THUMB_SIZE = 256

# 向量归一化epsilon
EPS = 1e-12
