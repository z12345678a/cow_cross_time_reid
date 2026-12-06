#!/usr/bin/env python3
"""标注结果校验：检查 LabelMe / X-AnyLabeling 导出的 JSON 是否合规。

用法
    # 校验单张（默认按 images/<stem>.jpg 推导）
    python scripts/06_check_annotation.py --label data/annotations/cow_body/v1/labels/11_2_f004500.json

    # 校验整个 labels 目录（孤儿标签、缺标签、重复、坐标越界）
    python scripts/06_check_annotation.py --scan

只读检查：不修改图片、不修改标签；叠加预览写入 outputs/annotations_check/。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1 = PROJECT_ROOT / "data/annotations/cow_body/v1"
IMAGES_DIR = V1 / "images"
LABELS_DIR = V1 / "labels"
PREVIEW_DIR = PROJECT_ROOT / "outputs/annotations_check"
ALLOWED_LABELS = {"cow", "ignore"}

COLORS = {"cow": (0, 200, 0), "ignore": (0, 165, 255)}


def _image_for(label_path: Path) -> Path:
    return IMAGES_DIR / f"{label_path.stem}.jpg"


def check_one(label_path: Path, render: bool = True) -> list[str]:
    errors: list[str] = []
    image_path = _image_for(label_path)
    if not image_path.is_file():
        return [f"缺少对应图片: {image_path.name}"]
    if not label_path.is_file():
        return [f"标签文件不存在: {label_path}"]

    try:
        data = json.loads(label_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"JSON 解析失败: {exc}"]

    img = cv2.imread(str(image_path))
    if img is None:
        return [f"图片无法解码: {image_path.name}"]
    h, w = img.shape[:2]

    name = Path(str(data.get("imagePath", ""))).name
    if name != image_path.name:
        errors.append(f"imagePath 不匹配: {data.get('imagePath')} != {image_path.name}")
    if int(data.get("imageWidth", -1)) != w or int(data.get("imageHeight", -1)) != h:
        errors.append(f"尺寸不匹配: JSON {data.get('imageWidth')}x{data.get('imageHeight')} != 实际 {w}x{h}")
    if data.get("imageData"):
        errors.append("imageData 非空：会显著增大文件，建议关闭内嵌图像")

    shapes = data.get("shapes") or []
    if not shapes:
        errors.append("没有任何标注框")

    counts: Counter = Counter()
    for i, s in enumerate(shapes):
        label = s.get("label")
        stype = s.get("shape_type", "rectangle")
        pts = s.get("points") or []
        if label not in ALLOWED_LABELS:
            errors.append(f"第 {i} 个框类别非法: {label}")
            continue
        counts[label] += 1
        if stype not in ("rectangle", "polygon"):
            errors.append(f"第 {i} 个框类型不支持: {stype}")
        if len(pts) < 2:
            errors.append(f"第 {i} 个框点数量不足")
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        if min(xs) < -2 or min(ys) < -2 or max(xs) > w + 2 or max(ys) > h + 2:
            errors.append(f"第 {i} 个框越界: x[{min(xs):.0f},{max(xs):.0f}] y[{min(ys):.0f},{max(ys):.0f}]")
        if max(xs) - min(xs) < 8 or max(ys) - min(ys) < 8:
            errors.append(f"第 {i} 个框过小: {max(xs)-min(xs):.0f}x{max(ys)-min(ys):.0f}")

    # 原始图未被修改：硬链接数应为 2，inode 与 data/images 一致
    st = image_path.stat()
    if st.st_nlink != 2:
        errors.append(f"工作区图片 nlink={st.st_nlink}（应为 2，说明被替换或复制）")
    parts = label_path.stem.rsplit("_f", 1)
    if len(parts) == 2:
        origin = PROJECT_ROOT / f"data/images/{parts[0]}/frame_{parts[1]}.jpg"
        if origin.is_file() and origin.stat().st_ino != st.st_ino:
            errors.append("工作区图片与 data/images 不是同一 inode（图片被修改或替换）")

    if render:
        for s in shapes:
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            x1, y1 = int(min(p[0] for p in pts)), int(min(p[1] for p in pts))
            x2, y2 = int(max(p[0] for p in pts)), int(max(p[1] for p in pts))
            color = COLORS.get(s.get("label"), (255, 0, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img, str(s.get("label")), (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        out = PREVIEW_DIR / f"{label_path.stem}_check.jpg"
        cv2.imwrite(str(out), img)
        print(f"叠加预览: {out.relative_to(PROJECT_ROOT)}")

    print(f"{label_path.name}: {dict(counts)}  共 {len(shapes)} 框")
    return errors


def scan() -> int:
    labels = sorted(LABELS_DIR.glob("*.json"))
    images = {p.stem for p in IMAGES_DIR.glob("*.jpg")}
    if not labels:
        print("labels 目录为空：尚未开始标注")
        return 0

    total_errors = 0
    cow_boxes = ignore_boxes = 0
    stems = Counter(p.stem for p in labels)
    for p in labels:
        errs = check_one(p, render=False)
        if errs:
            total_errors += len(errs)
            print(f"[FAIL] {p.name}")
            for e in errs:
                print(f"    - {e}")
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            c = Counter(s.get("label") for s in d.get("shapes", []))
            cow_boxes += c.get("cow", 0)
            ignore_boxes += c.get("ignore", 0)

    dup = [s for s, n in stems.items() if n > 1]
    orphan = sorted(set(stems) - images)
    missing = sorted(images - set(stems))
    if dup:
        print(f"[FAIL] 重复标签: {dup}")
    if orphan:
        print(f"[FAIL] 孤儿标签(无对应图片): {orphan}")
    print(f"\n已标注 {len(labels)}/{len(images)} 张，cow {cow_boxes} 框，ignore {ignore_boxes} 框")
    if missing:
        print(f"未标注 {len(missing)} 张（正常，标注推进中）")
    return 0 if (not total_errors and not dup and not orphan) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="标注 JSON 合规校验")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--label", help="单个 JSON 路径")
    group.add_argument("--scan", action="store_true", help="扫描整个 labels 目录")
    ap.add_argument("--no-render", action="store_true", help="不生成叠加预览")
    args = ap.parse_args()

    if args.scan:
        return scan()

    label_path = Path(args.label)
    if not label_path.is_absolute():
        label_path = PROJECT_ROOT / label_path
    errors = check_one(label_path, render=not args.no_render)
    print(f"发现 {len(errors)} 个问题")
    for e in errors:
        print(f"  - {e}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
