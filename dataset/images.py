import json
from pathlib import Path

import cv2
import numpy as np
import torch

# (tokenizer, training size, batch per GPU)
PROFILES = {
    "llamagen-512": ("llamagen", 512, 4),
}


def records(source):
    path = Path(source)
    if path.is_dir():
        rows = [
            str(p.resolve())
            for p in sorted(path.rglob("*"))
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file()
        ]
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = [str(path.resolve())]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array, image or folder")
    return rows


def resolve(row, root, key="image"):
    if isinstance(row, str):
        name = row
    else:
        name = row.get(key)
        if not name and key == "image":
            name = row.get("image_path")
    if not name:
        raise ValueError(f"Missing field {key}")
    return Path(root) / name


def read_rgb(path, size):
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Cannot read {path}")
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    return (
        cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 127.5
        - 1
    )


def batch(images, size):
    rgb = [
        im
        if im.shape[:2] == (size, size)
        else cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        for im in images
    ]
    return torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).contiguous()


class Images(torch.utils.data.Dataset):
    def __init__(self, source, root, profile):
        self.rows = records(source)
        self.root = root
        _, self.size, _ = PROFILES[profile]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return read_rgb(resolve(self.rows[index], self.root), self.size)

    def collate(self, images):
        return batch(images, self.size)
