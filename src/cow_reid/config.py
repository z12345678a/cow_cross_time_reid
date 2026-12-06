"""统一配置与路径解析。

设计目标
    1. 配置文件只写相对路径或变量占位，不出现服务器绝对路径。
    2. 所有路径解析集中在本模块，算法代码不自行拼接路径。
    3. 迁移到新机器时只需修改 .env，不改代码与配置。

支持的占位符
    ${PROJECT_ROOT}              项目根目录
    ${DATA_ROOT}                 数据根目录（默认 <项目根>/data，可用环境变量覆盖）
    ${MODEL_ROOT}                权重根目录（默认 <项目根>/models）
    ${VIDEO_ROOT}                原始视频根目录（来自环境变量，缺失时报错）
    ${ENV:NAME}                  环境变量
    ${ENV:NAME:default}          环境变量，缺失时用默认值
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

_TOKEN_RE = re.compile(r"\$\{([^}]+)\}")
_MISSING = object()


class ConfigError(RuntimeError):
    """配置缺失、占位符无法解析或路径非法。"""


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def find_project_root(start: str | Path | None = None) -> Path:
    """从给定位置向上查找同时包含 configs/ 与 src/ 的目录。"""
    cur = Path(start).resolve() if start else Path(__file__).resolve()
    if cur.is_file():
        cur = cur.parent
    for p in (cur, *cur.parents):
        if (p / "configs").is_dir() and (p / "src").is_dir():
            return p
    raise ConfigError(
        f"无法定位项目根目录（从 {cur} 向上未找到同时含 configs/ 与 src/ 的目录）"
    )


def load_dotenv(path: str | Path) -> dict[str, str]:
    """读取 KEY=VALUE 形式的 .env，忽略空行与 # 注释。不覆盖已存在环境变量。"""
    p = Path(path)
    values: dict[str, str] = {}
    if not p.is_file():
        return values
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if val and val[0] in ("'", '"') and val[-1] == val[0]:
            val = val[1:-1]
        values[key] = val
    return values


def _token_value(name: str, ctx: Mapping[str, str | None]) -> str:
    if name.startswith("ENV:"):
        parts = name.split(":", 2)
        var = parts[1]
        default = parts[2] if len(parts) > 2 else None
        val = os.environ.get(var, default)
        if val is None or val == "":
            raise ConfigError(
                f"环境变量 {var} 未设置（占位符 ${{{name}}}）。"
                f"请在 .env 或 shell 中配置后重试。"
            )
        return str(val)

    if name not in ctx:
        raise ConfigError(f"未知占位符 ${{{name}}}")
    val = ctx[name]
    if val is None or val == "":
        raise ConfigError(
            f"占位符 ${{{name}}} 未解析：请设置对应环境变量"
            "（COW_REID_DATA_ROOT / COW_REID_MODEL_ROOT / COW_VIDEO_ROOT）"
        )
    return str(val)


def _resolve_str(value: str, ctx: Mapping[str, str | None]) -> str:
    def _sub(m: re.Match) -> str:
        return _token_value(m.group(1), ctx)

    return _TOKEN_RE.sub(_sub, value)


def resolve_tokens(value: Any, ctx: Mapping[str, str | None]) -> Any:
    """递归解析 dict/list/str 中的占位符。"""
    if isinstance(value, str):
        return _resolve_str(value, ctx)
    if isinstance(value, dict):
        return {k: resolve_tokens(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_tokens(v, ctx) for v in value]
    return value


def _set_by_dotted_path(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = data
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _to_path(value: str | Path, base: Path) -> Path:
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


# --------------------------------------------------------------------------
# 配置对象
# --------------------------------------------------------------------------
class Config:
    """已完成占位符解析的配置。"""

    def __init__(
        self,
        raw: Mapping[str, Any],
        project_root: Path,
        data_root: Path,
        model_root: Path,
        video_root: Path | None,
        source_file: Path | None = None,
    ) -> None:
        self.raw = dict(raw)
        self.project_root = project_root
        self.data_root = data_root
        self.model_root = model_root
        self.video_root = video_root
        self.source_file = source_file

    # -- 通用取值 ---------------------------------------------------------
    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        cur: Any = self.raw
        for k in dotted.split("."):
            if not isinstance(cur, dict) or k not in cur:
                if default is _MISSING:
                    raise ConfigError(f"配置项缺失: {dotted}")
                return default
            cur = cur[k]
        return cur

    def get_int(self, dotted: str, default: Any = _MISSING) -> int:
        return int(self.get(dotted, default))

    def get_float(self, dotted: str, default: Any = _MISSING) -> float:
        return float(self.get(dotted, default))

    # -- 路径 -------------------------------------------------------------
    def path(self, dotted: str, default: Any = _MISSING) -> Path:
        value = self.get(dotted, default)
        if value is _MISSING:
            raise ConfigError(f"路径配置缺失: {dotted}")
        return _to_path(value, self.project_root)

    def require(self, dotted: str, must_exist: bool = True) -> Path:
        p = self.path(dotted)
        if must_exist and not p.exists():
            raise ConfigError(f"路径不存在: {dotted} -> {p}")
        return p

    def video_path(self, file_name: str) -> Path:
        """按文件名解析原始视频路径，视频根目录来自环境变量。"""
        if self.video_root is None:
            raise ConfigError(
                "未配置原始视频根目录：请设置环境变量 COW_VIDEO_ROOT（可写入 .env）"
            )
        return (self.video_root / file_name).resolve()

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_file": str(self.source_file) if self.source_file else None,
            "project_root": str(self.project_root),
            "data_root": str(self.data_root),
            "model_root": str(self.model_root),
            "video_root": str(self.video_root) if self.video_root else None,
            "raw": self.raw,
        }


# --------------------------------------------------------------------------
# 加载入口
# --------------------------------------------------------------------------
def load_config(
    path: str | Path = "configs/core/project.yaml",
    overrides: Mapping[str, Any] | None = None,
    project_root: str | Path | None = None,
    env_file: str | Path | None = None,
) -> Config:
    """加载 YAML 配置并解析全部占位符。

    parameters
        path          配置文件路径；相对路径按项目根解析
        overrides     点号键覆盖，如 {"runtime.device": 0}
        project_root  显式指定项目根（默认自动向上查找）
        env_file      显式指定 .env（默认 <项目根>/.env）
    """
    root = Path(project_root).resolve() if project_root else find_project_root()

    # .env 只补充缺失的环境变量，不覆盖已存在的
    dotenv = load_dotenv(env_file or (root / ".env"))
    for k, v in dotenv.items():
        os.environ.setdefault(k, v)

    cfg_file = Path(path)
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file
    cfg_file = cfg_file.resolve()
    if not cfg_file.is_file():
        raise ConfigError(f"配置文件不存在: {cfg_file}")

    data_root = _to_path(os.environ.get("COW_REID_DATA_ROOT") or (root / "data"), root)
    model_root = _to_path(os.environ.get("COW_REID_MODEL_ROOT") or (root / "models"), root)
    video_env = os.environ.get("COW_VIDEO_ROOT", "").strip()
    video_root = _to_path(video_env, root) if video_env else None

    ctx = {
        "PROJECT_ROOT": str(root),
        "DATA_ROOT": str(data_root),
        "MODEL_ROOT": str(model_root),
        "VIDEO_ROOT": str(video_root) if video_root else None,
    }

    with cfg_file.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"配置根节点必须是映射: {cfg_file}")

    for dotted, value in (overrides or {}).items():
        _set_by_dotted_path(raw, dotted, value)

    resolved = resolve_tokens(raw, ctx)
    return Config(
        raw=resolved,
        project_root=root,
        data_root=data_root,
        model_root=model_root,
        video_root=video_root,
        source_file=cfg_file,
    )


def dataset_videos(cfg: Config) -> list[dict[str, Any]]:
    """把数据集配置整理成扁平列表，便于遍历。"""
    videos = cfg.get("videos", {})
    out = []
    for name, meta in videos.items():
        item = {"name": name, **meta}
        item["path"] = cfg.video_path(meta["file"])
        out.append(item)
    return out


def iter_splits(cfg: Config) -> Iterable[tuple[str, list[str]]]:
    """产出 (split, [视频名])。"""
    for split, names in cfg.get("splits", {}).items():
        yield split, list(names)
