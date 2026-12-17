"""本机历史配置及留出候选的进程级覆盖，不修改原有环境文件或全局默认值。"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values


PROFILE_PATH = Path(__file__).with_name("local_profiles.json")
BACKEND_PORT = 18000
FRONTEND_PORT = 5173


def environment_value(value: Any) -> str:
    """把配置值转换为RAGConfig能够读取的环境变量字符串。"""
    if isinstance(value, bool):
        return str(value).lower()
    return "" if value is None else str(value)


def local_profile_names() -> tuple[str, ...]:
    """返回登记的本机配置名称，供命令入口与配置校验共用。"""
    specification = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    return tuple(specification["profiles"])


@dataclass(frozen=True)
class LocalLaunch:
    """保存选定配置、子进程环境和可公开展示的参数。"""

    root: Path
    profile: str
    version: str
    state_dir: Path
    environment: dict[str, str]
    overrides: dict[str, Any]

    def public_settings(self) -> dict[str, Any]:
        """只返回明确登记的非敏感覆盖项，不导出继承的凭据。"""
        return {
            "profile": self.profile,
            "version": self.version,
            "frontend_url": f"http://localhost:{FRONTEND_PORT}",
            "backend_url": f"http://127.0.0.1:{BACKEND_PORT}",
            "state_directory": str(self.state_dir),
            "overrides": dict(self.overrides),
        }


def build_local_launch(
    root: Path, profile: str = "reliable", inherited: Mapping[str, str] | None = None,
) -> LocalLaunch:
    """合并本地凭据与登记覆盖值，并为不同配置隔离记忆、检查点和日志。"""
    root = root.resolve()
    specification = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    if profile not in specification["profiles"]:
        raise ValueError("未知本机配置，可选：" + "、".join(specification["profiles"]))
    version = specification.get("profile_versions", {}).get(profile, specification["version"])
    environment = {
        name: value for name, value in dotenv_values(root / ".env").items()
        if value is not None
    }
    environment.update(os.environ if inherited is None else inherited)
    overrides = {**specification["shared"], **specification["profiles"][profile]}
    state_dir = root / "训练结果数据/本机运行" / version / profile
    overrides.update({
        "MEMORY_DB_PATH": str(state_dir / "chat_memory.db"),
        "AGENT_LANGGRAPH_CHECKPOINT_PATH": str(state_dir / "checkpoints.sqlite"),
        "QUERY_CACHE_DB": str(state_dir / "query_cache.db"),
        "OBSERVABILITY_LOG_DIR": str(state_dir / "logs"),
        "QUERY_CACHE_VERSION": version + "-" + profile,
    })
    # 固定快照优先使用本机绑定；两项必须来自同一份配置，不能混用不同快照。
    binding_path = root / "src/config/local_profiles.local.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8")) if binding_path.is_file() else environment
    source_path = binding.get("FINANCIAL_SOURCE_MANIFEST_PATH", "").strip()
    overrides["FINANCIAL_SOURCE_MANIFEST_PATH"] = str((root / source_path).resolve()) if source_path else ""
    overrides["FINANCIAL_SOURCE_MANIFEST_SHA256"] = binding.get("FINANCIAL_SOURCE_MANIFEST_SHA256", "").strip()
    environment.update({name: environment_value(value) for name, value in overrides.items()})
    environment["PYTHONPATH"] = os.pathsep.join((str(root), str(root / "src")))
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["VITE_API_URL"] = f"http://localhost:{BACKEND_PORT}"
    environment["LOCAL_APP_PROFILE"] = profile
    environment["LOCAL_APP_VERSION"] = version
    return LocalLaunch(root, profile, version, state_dir, environment, overrides)


def verify_source_manifest(launch: LocalLaunch) -> bool:
    """核验已验收来源清单的字节身份，不读取或认证财务业务内容。"""
    path = Path(launch.environment["FINANCIAL_SOURCE_MANIFEST_PATH"])
    if not path.is_file():
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == launch.environment[
        "FINANCIAL_SOURCE_MANIFEST_SHA256"
    ]
