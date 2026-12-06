"""清单、校验和与注册表读写。"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """计算文件 SHA256。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """写 CSV（UTF-8 BOM，便于 Excel 直接打开）。字段顺序保持稳定。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"拒绝写入空清单: {p}")
    fields = list(fieldnames or rows[0].keys())
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return p


def write_sha256sums(path: str | Path, entries: Iterable[tuple[str, str]]) -> Path:
    """按 sha256sum 兼容格式写出：<hash>  <relative_path>。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for rel_path, digest in entries:
            f.write(f"{digest}  {rel_path}\n")
    return p


def dataset_fingerprint(entries: Iterable[tuple[str, str]]) -> str:
    """数据集指纹：对 (相对路径, sha256) 排序拼接后取 SHA256。"""
    joined = "\n".join(f"{rel}\t{digest}" for rel, digest in sorted(entries))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
