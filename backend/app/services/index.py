import numpy as np
import faiss
import json
from pathlib import Path
from PIL import Image
from app.core.config import IMAGES_DIR, INDEX_DIR
from app.services.clip_model import ClipService

FAISS_PATH = INDEX_DIR / "faiss.index"
IDS_PATH = INDEX_DIR / "ids.npy"
META_PATH = INDEX_DIR / "meta.jsonl"

def load_meta():
    metas = []
    if not META_PATH.exists():
        return metas
    with open(META_PATH, "r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return metas

def build_faiss_index(clip: ClipService, progress_cb=None):
    metas = load_meta()
    if len(metas) == 0:
        raise RuntimeError("No images found. Upload dataset first.")

    feats = []
    ids = []
    total = len(metas)

    for i, m in enumerate(metas):
        img_path = IMAGES_DIR / m["image_file"]
        if not img_path.exists():
            print(f"Warning: File not found {img_path}, skipping...")
            continue

        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                vec = clip.image_encoder(im)
            feats.append(vec)
            ids.append(m["id"])
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

        if progress_cb:
            progress_cb(int((i + 1) / total * 100), f"Encoded {i+1}/{total}")

    X = np.stack(feats).astype(np.float32)   # (N, D)
    D = X.shape[1]

    index = faiss.IndexFlatIP(D)
    index.add(X)

    faiss.write_index(index, str(FAISS_PATH))
    np.save(IDS_PATH, np.array(ids, dtype=object))

    return {"count": len(ids), "dim": D}
