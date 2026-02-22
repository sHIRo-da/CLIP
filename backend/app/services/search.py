import numpy as np
import faiss
import json
from app.core.config import INDEX_DIR, IMAGES_DIR, THUMBS_DIR
from app.services.clip_model import ClipService
from PIL import Image

FAISS_PATH = INDEX_DIR / "faiss.index"
IDS_PATH = INDEX_DIR / "ids.npy"
META_PATH = INDEX_DIR / "meta.jsonl"

def load_index_and_ids():
    if not FAISS_PATH.exists() or not IDS_PATH.exists():
        return None, None
    index = faiss.read_index(str(FAISS_PATH))
    ids = np.load(IDS_PATH, allow_pickle=True)
    return index, ids

def load_meta_map():
    meta_map = {}
    if not META_PATH.exists():
        return meta_map
    with open(META_PATH, "r", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            meta_map[m["id"]] = m
    return meta_map

def search_vector(vec: np.ndarray, top_k: int = 12):
    index, ids = load_index_and_ids()
    if index is None:
        raise RuntimeError("Index not built yet.")
    q = vec.reshape(1, -1).astype(np.float32)
    scores, idxs = index.search(q, top_k)
    return scores[0], idxs[0], ids

def format_results(scores, idxs, ids, meta_map):
    results = []
    seen_identifiers = set()
    for s, ix in zip(scores, idxs):
        if ix < 0:
            continue
        img_id = str(ids[ix])
        m = meta_map.get(img_id)
        if not m:
            continue

        file_hash = m.get("hash")
        identifier = file_hash if file_hash else m.get("image_file")
        
        if identifier in seen_identifiers:
            continue
        seen_identifiers.add(identifier)
        results.append({
            "id": img_id,
            "score": float(s),
            "thumb_url": f"/api/assets/thumbs/{m['thumb_file']}",
            "image_url": f"/api/assets/images/{m['image_file']}",
            "original_name": m.get("original_name", "")
        })
    return results

def search_by_text(clip: ClipService, text: str, top_k: int = 12):
    vec = clip.text_encoder(text)
    scores, idxs, ids = search_vector(vec, top_k=top_k)
    meta_map = load_meta_map()
    return format_results(scores, idxs, ids, meta_map)

def search_by_image(clip: ClipService, image:Image.Image , top_k: int = 12):
    vec = clip.image_encoder(image)
    scores, idxs, ids = search_vector(vec, top_k=top_k)
    meta_map = load_meta_map()
    return format_results(scores, idxs, ids, meta_map)
