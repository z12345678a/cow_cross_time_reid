"""身份注册表与 Ear ID 相关工具。

迁移来源: ctreid.data.ear_tag_registry（P2 统一收敛）。
函数签名保持与原实现完全一致，旧 import 路径通过 ctreid.data re-export 兼容。
"""
from cow_reid.identity.ear_tag_registry import (
    load_identity_registry,
    get_confirmed_ids,
    get_identity,
)

__all__ = [
    "load_identity_registry",
    "get_confirmed_ids",
    "get_identity",
]
