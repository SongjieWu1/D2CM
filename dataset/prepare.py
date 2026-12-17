"""Convert local manifests only. Never infer ground truth from file order."""

import argparse
import json
from pathlib import Path
import re


def convert(source, mode, old_root=None):
    if mode == "mario":
        for i, line in enumerate(source.read_text(encoding="utf-8").splitlines()):
            matches = re.findall(r"'([^']+)'", line)
            text = " ".join(dict.fromkeys(s.strip() for s in matches if s.strip()))
            if text:
                yield dict(
                    image=f"{i}.jpg",
                    raw_text=text,
                    prompt=line.strip(),
                    original_index=i,
                )
        return
    data = json.loads(source.read_text(encoding="utf-8"))
    if mode == "anytext":
        for item in data["data_list"]:
            text = " ".join(
                ann["text"] for ann in item["annotations"] if ann.get("valid", True)
            )
            if text.strip():
                yield dict(
                    image=item["img_name"],
                    raw_text=text,
                    prompt=item.get("caption", ""),
                )
    elif mode == "references":
        # Archived image_path points to a prediction. Reuse its basename with a separate GT root.
        for item in data:
            yield dict(image=Path(item["image_path"]).name, raw_text=item["raw_text"])
    elif mode == "train":
        for image in data:
            name = Path(image)
            if old_root:
                name = name.relative_to(old_root)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(
                    "Provide --old-root to strip the original mount prefix"
                )
            yield str(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "references", "anytext", "mario"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--old-root", type=Path)
    p.add_argument("--check-root", type=Path)
    args = p.parse_args()
    rows = list(convert(args.source, args.mode, args.old_root))
    if not rows:
        p.error("No samples")
    if args.mode != "train" and len({r["image"] for r in rows}) != len(rows):
        p.error("Duplicate filenames. Check the source manifest.")
    if args.check_root:
        for row in rows:
            image = row if isinstance(row, str) else row["image"]
            if not (args.check_root / image).is_file():
                raise FileNotFoundError(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"{len(rows)} samples -> {args.output}")


if __name__ == "__main__":
    main()
