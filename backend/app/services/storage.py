import json
import uuid
from pathlib import Path
from PIL import Image
from app.core.config import IMAGES_DIR, THUMBS_DIR, INDEX_DIR, THUMB_SIZE

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

META_PATH = INDEX_DIR / "meta.jsonl"

def save_image_and_thumb(file_bytes: bytes, original_name: str):
    img_id = str(uuid.uuid4())
    suffix = Path(original_name).suffix.lower() or ".jpg"
    img_filename = f"{img_id}{suffix}"
    thumb_filename = f"{img_id}.jpg"

    img_path = IMAGES_DIR / img_filename
    thumb_path = THUMBS_DIR / thumb_filename

    # 保存原图
    with open(img_path, "wb") as f:
        f.write(file_bytes)

    # 生成缩略图（统一 jpg）
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((THUMB_SIZE, THUMB_SIZE))
        im.save(thumb_path, format="JPEG", quality=85)

    meta = {
        "id": img_id,
        "image_file": img_filename,
        "thumb_file": thumb_filename,
        "original_name": original_name,
    }
    with open(META_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    return meta
