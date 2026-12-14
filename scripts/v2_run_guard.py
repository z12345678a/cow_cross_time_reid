#!/usr/bin/env python3
"""V2 脚本运行安全与可追溯性工具。

为 audit / migrate / validate 提供统一能力：
  - 每次运行创建独立目录，默认拒绝覆盖已存在目录；
  - 记录脚本版本、运行时间、命令、解释器；
  - 记录输入路径及 SHA256（目录使用清单摘要）；
  - 与上一次运行比较，记录缺失、新增、删除、哈希变化；
  - 将运行状态、异常和产物写入 run_metadata.json。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

GUARD_VERSION = "1.0.0"
METADATA_NAME = "run_metadata.json"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_digest(path: Path) -> tuple[str, int, int]:
    """目录清单摘要：对 (相对路径, 大小, 文件 SHA256) 排序后做 SHA256。"""
    h = hashlib.sha256()
    files = total = 0
    for p in sorted(x for x in path.rglob("*") if x.is_file()):
        rel = p.relative_to(path).as_posix()
        try:
            st = p.stat()
            digest = sha256_file(p)
        except OSError as exc:
            h.update(f"{rel}\0ERROR:{exc}\n".encode("utf-8"))
            continue
        h.update(f"{rel}\0{st.st_size}\0{digest}\n".encode("utf-8"))
        files += 1
        total += st.st_size
    return h.hexdigest(), files, total


def describe_path(path: Path, role: str) -> dict:
    path = Path(path)
    rec = {
        "role": role,
        "path": str(path),
        "exists": path.exists(),
        "type": "",
        "sha256": "",
        "size_bytes": 0,
        "file_count": 0,
        "modified_time": "",
        "error": "",
    }
    if not rec["exists"]:
        rec["type"] = "missing"
        return rec
    try:
        st = path.stat()
        rec["modified_time"] = datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")
        if path.is_file():
            rec.update(type="file", sha256=sha256_file(path), size_bytes=st.st_size, file_count=1)
        elif path.is_dir():
            digest, files, total = dir_digest(path)
            rec.update(type="directory", sha256=digest, size_bytes=total, file_count=files)
        else:
            rec["type"] = "other"
    except OSError as exc:
        rec["error"] = str(exc)
    return rec


class Run:
    """一次脚本运行的安全上下文与元数据记录器。"""

    def __init__(
        self,
        script_name: str,
        script_path: Path,
        run_root: Path,
        out_dir: str | None = None,
        profile: str = "temp",
        baseline_metadata: str | None = None,
        official_outputs: list[str] | None = None,
    ) -> None:
        if profile not in {"temp", "formal"}:
            raise SystemExit(f"未知 profile：{profile}；仅支持 temp / formal")
        self.script_name = script_name
        self.script_path = Path(script_path).resolve()
        self.profile = profile
        self.run_root = Path(run_root)
        self.official_outputs = [str(p) for p in (official_outputs or [])]
        self.baseline_metadata = Path(baseline_metadata) if baseline_metadata else None
        self.run_dir = self._prepare_dir(out_dir)
        self.run_id = self.run_dir.name
        self.started_at = now_iso()
        self.inputs: list[dict] = []
        self.comparison: dict = {}
        self.anomalies: list[dict] = []
        self.outputs: list[dict] = []
        self.script_stamp = self._script_stamp()
        self._extra_anomalies: list[dict] = []

    # ---------- 目录 ----------
    def _prepare_dir(self, out_dir: str | None) -> Path:
        if out_dir:
            path = Path(out_dir).resolve()
            if path.exists():
                raise SystemExit(f"输出目录已存在，拒绝覆盖：{path}；请显式指定新的输出目录")
            path.mkdir(parents=True, exist_ok=False)
            return path
        self.run_root.mkdir(parents=True, exist_ok=True)
        base = datetime.now().strftime("run_%Y%m%dT%H%M%S") + f"_{os.getpid()}"
        path = self.run_root / base
        index = 1
        while path.exists():
            path = self.run_root / f"{base}_{index}"
            index += 1
        path.mkdir(parents=True)
        return path

    # ---------- 脚本版本 ----------
    def _git_commit(self) -> str:
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.script_path.parent), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def _script_stamp(self) -> dict:
        st = self.script_path.stat()
        return {
            "path": str(self.script_path),
            "sha256": sha256_file(self.script_path),
            "size_bytes": st.st_size,
            "modified_time": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
            "git_commit": self._git_commit(),
            "guard_version": GUARD_VERSION,
        }

    # ---------- 输入 ----------
    def collect_inputs(self, specs: list[tuple[Path, str]]) -> list[dict]:
        seen: set[str] = set()
        self.inputs = []
        for path, role in specs:
            key = str(Path(path))
            if key in seen:
                continue
            seen.add(key)
            self.inputs.append(describe_path(Path(path), role))
        self.comparison = self._compare_inputs()
        self.anomalies = self._build_anomalies()
        return self.inputs

    def _baseline_path(self) -> Path | None:
        if self.baseline_metadata:
            if self.baseline_metadata.is_file():
                return self.baseline_metadata
            self._extra_anomalies.append({
                "type": "baseline_missing", "path": str(self.baseline_metadata),
                "detail": "指定的上一轮元数据不存在，无法做哈希变化比较",
            })
            return None
        candidates = [p for p in self.run_root.glob(f"*/{METADATA_NAME}") if p.parent != self.run_dir]
        if not candidates:
            return None
        return sorted(candidates, key=lambda p: p.parent.name)[-1]

    def _compare_inputs(self) -> dict:
        baseline = self._baseline_path()
        if not baseline:
            return {
                "baseline_run_id": "", "baseline_metadata": "",
                "changed": [], "added": [], "removed": [], "missing_now": [],
            }
        try:
            previous = json.loads(baseline.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self._extra_anomalies.append({
                "type": "baseline_invalid", "path": str(baseline), "detail": str(exc),
            })
            return {
                "baseline_run_id": "", "baseline_metadata": str(baseline),
                "changed": [], "added": [], "removed": [], "missing_now": [],
            }
        prev_map = {row["path"]: row for row in previous.get("inputs", [])}
        cur_map = {row["path"]: row for row in self.inputs}
        changed = [
            p for p in cur_map
            if p in prev_map and cur_map[p]["sha256"] and prev_map[p]["sha256"]
            and cur_map[p]["sha256"] != prev_map[p]["sha256"]
        ]
        added = [p for p in cur_map if p not in prev_map]
        removed = [p for p in prev_map if p not in cur_map]
        missing_now = [p for p, row in cur_map.items() if not row["exists"]]
        return {
            "baseline_run_id": previous.get("run_id", ""),
            "baseline_metadata": str(baseline),
            "changed": changed,
            "added": added,
            "removed": removed,
            "missing_now": missing_now,
        }

    def _build_anomalies(self) -> list[dict]:
        rows: list[dict] = list(self._extra_anomalies)
        for p in self.comparison.get("missing_now", []):
            rows.append({"type": "input_missing", "path": p, "detail": "输入路径不存在"})
        for p in self.comparison.get("changed", []):
            rows.append({"type": "input_changed", "path": p, "detail": "输入 SHA256 与上一轮不同"})
        for p in self.comparison.get("added", []):
            rows.append({"type": "input_added", "path": p, "detail": "本轮新增输入路径"})
        for p in self.comparison.get("removed", []):
            rows.append({"type": "input_removed", "path": p, "detail": "上一轮存在、本轮未采集的输入"})
        return rows

    # ---------- 输出与收尾 ----------
    def record_outputs(self, paths: list[Path]) -> None:
        self.outputs = [describe_path(Path(p), "output") for p in paths]

    def finish(self, status: str, error: str | None = None, extra: dict | None = None) -> dict:
        payload = {
            "run_id": self.run_id,
            "script": self.script_name,
            "script_version": self.script_stamp,
            "guard_version": GUARD_VERSION,
            "started_at": self.started_at,
            "finished_at": now_iso(),
            "status": status,
            "profile": self.profile,
            "run_dir": str(self.run_dir),
            "run_root": str(self.run_root),
            "official_outputs": self.official_outputs,
            "command": sys.argv,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "inputs": self.inputs,
            "input_comparison": self.comparison,
            "anomalies": self.anomalies + ([{"type": "exception", "path": "", "detail": error}] if error else []),
            "outputs": self.outputs,
            "extra": extra or {},
            "error": error,
        }
        target = self.run_dir / METADATA_NAME
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return payload

    def print_summary(self) -> None:
        print(f"运行目录：{self.run_dir}")
        print(f"运行模式：{self.profile}；元数据：{self.run_dir / METADATA_NAME}")
        if self.comparison.get("baseline_run_id"):
            print(
                "输入比较："
                f"变化 {len(self.comparison.get('changed', []))} / "
                f"新增 {len(self.comparison.get('added', []))} / "
                f"移除 {len(self.comparison.get('removed', []))} / "
                f"缺失 {len(self.comparison.get('missing_now', []))}"
            )
        else:
            print("输入比较：无上一轮基线（首次运行）")
