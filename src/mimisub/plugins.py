"""Optional downloadable local-AI plugin manager for MimiSub.

Keeps the core portable desktop package lightweight while allowing users to install
optional heavy runtimes on demand into `./data/plugins/` (100% green/portable):
- `local-asr`: faster-whisper + CTranslate2 (anime-whisper, kotoba-whisper, large-v3-turbo)
- `mlx-asr`: mlx-whisper (macOS Apple Silicon native Metal GPU acceleration)
- `demucs`: Demucs + PyTorch vocal/BGM separation

Works on Windows, macOS, and Linux even when Python and `uv` are NOT installed on the machine:
automatically bootstraps a standalone `uv` binary (~15 MB) from PyPI (or a China mirror) and
creates isolated per-plugin virtual environments inside `./data/plugins/<plugin_id>/.venv`.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import platform
import re
import shutil
import stat
import sys
import threading
import time
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from mimisub.platform_utils import get_user_config_dir, is_apple_silicon, run_subprocess

PluginId = Literal["local-asr", "mlx-asr", "demucs"]

PYPI_MIRRORS: dict[str, dict[str, str]] = {
    "tsinghua": {
        "id": "tsinghua",
        "index_url": "https://pypi.tuna.tsinghua.edu.cn/simple",
        "python_mirror": "https://registry.npmmirror.com/-/binary/python-build-standalone",
    },
    "aliyun": {
        "id": "aliyun",
        "index_url": "https://mirrors.aliyun.com/pypi/simple",
        "python_mirror": "https://registry.npmmirror.com/-/binary/python-build-standalone",
    },
    "pypi": {
        "id": "pypi",
        "index_url": "https://pypi.org/simple",
        "python_mirror": "",
    },
}

PYTORCH_CU124_INDEX = "https://download.pytorch.org/whl/cu124"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass(frozen=True)
class PluginSpec:
    id: PluginId
    import_name: str
    packages: tuple[str, ...]
    gpu_packages: tuple[str, ...] = ()
    supports_gpu_option: bool = False
    apple_silicon_only: bool = False
    approx_size_mb: int = 120
    approx_gpu_size_mb: int = 650


PLUGIN_SPECS: dict[str, PluginSpec] = {
    "local-asr": PluginSpec(
        id="local-asr",
        import_name="faster_whisper",
        packages=("faster-whisper>=1.1.0", "ctranslate2>=4.5.0"),
        gpu_packages=("nvidia-cublas-cu12", "nvidia-cudnn-cu12"),
        supports_gpu_option=True,
        apple_silicon_only=False,
        approx_size_mb=120,
        approx_gpu_size_mb=680,
    ),
    "mlx-asr": PluginSpec(
        id="mlx-asr",
        import_name="mlx_whisper",
        packages=("mlx-whisper>=0.4.0",),
        gpu_packages=(),
        supports_gpu_option=False,
        apple_silicon_only=True,
        approx_size_mb=180,
        approx_gpu_size_mb=180,
    ),
    "demucs": PluginSpec(
        id="demucs",
        import_name="demucs",
        packages=("demucs>=4.0.1", "torch>=2.2.0", "torchaudio>=2.2.0"),
        gpu_packages=(),
        supports_gpu_option=True,
        apple_silicon_only=False,
        approx_size_mb=650,
        approx_gpu_size_mb=2400,
    ),
}


def is_plugin_supported_on_platform(spec: PluginSpec) -> bool:
    if spec.apple_silicon_only:
        return is_apple_silicon()
    return True


def get_plugins_root(config_dir: Path | None = None) -> Path:
    base = config_dir if config_dir is not None else get_user_config_dir()
    return base / "plugins"


def _venv_python_path(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def get_plugin_dir(plugin_id: str, config_dir: Path | None = None) -> Path:
    return get_plugins_root(config_dir) / plugin_id


def read_plugin_metadata(plugin_id: str, config_dir: Path | None = None) -> dict[str, Any] | None:
    meta_path = get_plugin_dir(plugin_id, config_dir) / "plugin.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def get_plugin_python(plugin_id: str, config_dir: Path | None = None) -> Path | None:
    """Return the isolated venv Python executable for an installed plugin, or None."""
    pdir = get_plugin_dir(plugin_id, config_dir)
    if not (pdir / "plugin.json").is_file():
        return None
    py = _venv_python_path(pdir / ".venv")
    return py if py.is_file() else None


def is_builtin_available(plugin_id: str) -> bool:
    spec = PLUGIN_SPECS.get(plugin_id)
    if spec is None:
        return False
    return importlib.util.find_spec(spec.import_name) is not None


def get_plugin_source(
    plugin_id: str, config_dir: Path | None = None
) -> Literal["builtin", "plugin", "none"]:
    if is_builtin_available(plugin_id):
        return "builtin"
    if get_plugin_python(plugin_id, config_dir) is not None:
        return "plugin"
    return "none"


def is_plugin_available(plugin_id: str, config_dir: Path | None = None) -> bool:
    return get_plugin_source(plugin_id, config_dir) != "none"


def detect_available_cuda_count(config_dir: Path | None = None) -> int:
    """Return detected CUDA GPU count across main Python env or installed plugins."""
    try:
        import ctranslate2

        cnt = int(ctranslate2.get_cuda_device_count())
        if cnt > 0:
            return cnt
    except Exception:
        pass
    for pid in ("local-asr", "demucs"):
        meta = read_plugin_metadata(pid, config_dir)
        if meta and isinstance(meta.get("cuda_gpu_count"), int) and meta["cuda_gpu_count"] > 0:
            return int(meta["cuda_gpu_count"])
    return 0


def build_plugin_subprocess_env(
    plugin_id: str,
    config_dir: Path | None = None,
) -> dict[str, str]:
    """Construct environment variables for running a plugin venv worker (incl. CUDA DLL paths)."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    pdir = get_plugin_dir(plugin_id, config_dir)
    venv_dir = pdir / ".venv"
    nvidia_dirs: list[str] = []
    if sys.platform == "win32":
        sp = venv_dir / "Lib" / "site-packages" / "nvidia"
        if sp.is_dir():
            for sub in sp.iterdir():
                for leaf in ("bin", "lib"):
                    cand = sub / leaf
                    if cand.is_dir():
                        nvidia_dirs.append(str(cand))
        if nvidia_dirs:
            env["PATH"] = os.pathsep.join([*nvidia_dirs, env.get("PATH", "")])
    elif sys.platform.startswith("linux"):
        for sp in venv_dir.glob("lib/python*/site-packages/nvidia"):
            if sp.is_dir():
                for sub in sp.iterdir():
                    cand = sub / "lib"
                    if cand.is_dir():
                        nvidia_dirs.append(str(cand))
        if nvidia_dirs:
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = os.pathsep.join([*nvidia_dirs, *([prev] if prev else [])])

    # Keep HuggingFace / Torch model caches inside portable `./data/models_cache` if portable
    cache_root = get_plugins_root(config_dir).parent / "models_cache"
    env.setdefault("HF_HOME", str(cache_root / "huggingface"))
    env.setdefault("TORCH_HOME", str(cache_root / "torch"))
    return env


def _compute_dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _preferred_uv_wheel_tags() -> list[str]:
    mach = platform.machine().lower()
    if sys.platform == "win32":
        if mach in {"arm64", "aarch64"}:
            return ["win_arm64.whl", "win_amd64.whl"]
        if mach in {"x86", "i386", "i686"}:
            return ["win32.whl"]
        return ["win_amd64.whl"]
    if sys.platform == "darwin":
        if mach in {"arm64", "aarch64"}:
            return ["arm64.whl"]
        return ["x86_64.whl"]
    # Linux
    if mach in {"arm64", "aarch64"}:
        return ["manylinux2014_aarch64", "manylinux_2_17_aarch64", "manylinux_2_28_aarch64"]
    return ["manylinux_2_17_x86_64", "manylinux2014_x86_64", "manylinux_2_28_x86_64"]


def _parse_wheel_version(filename: str) -> tuple[int, ...]:
    m = re.search(r"uv-([0-9]+(?:\.[0-9]+)*)-", filename)
    if not m:
        return (0,)
    try:
        return tuple(int(part) for part in m.group(1).split("."))
    except ValueError:
        return (0,)


def _select_uv_wheel_url(simple_html: str, base_url: str) -> tuple[str, str]:
    """Pick the newest platform-compatible `uv` wheel URL from a PEP 503 simple index page."""
    hrefs = re.findall(r'href="([^"]+\.whl[^"]*)"', simple_html)
    tags = _preferred_uv_wheel_tags()
    candidates: list[tuple[int, tuple[int, ...], str, str]] = []

    for raw_href in hrefs:
        clean_href = raw_href.split("#", 1)[0]
        fname = urllib.parse.unquote(clean_href.rsplit("/", 1)[-1])
        if "musllinux" in fname:
            continue
        for tag_priority, tag in enumerate(tags):
            if tag in fname:
                ver = _parse_wheel_version(fname)
                full_url = urllib.parse.urljoin(base_url, clean_href)
                candidates.append((-tag_priority, ver, fname, full_url))
                break

    if not candidates:
        plat = f"{sys.platform}/{platform.machine()}"
        raise RuntimeError(f"未在镜像源找到适用于当前平台的 uv 安装器 ({plat})")

    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, best_name, best_url = candidates[-1]
    return best_name, best_url


@dataclass
class PluginTaskState:
    plugin_id: str
    status: Literal["idle", "installing", "installed", "error", "cancelled"] = "idle"
    progress: float = 0.0
    message: str = ""
    error: str = ""
    logs: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def append_log(self, line: str) -> None:
        cleaned = line.strip()
        if not cleaned:
            return
        self.logs.append(cleaned)
        if len(self.logs) > 120:
            del self.logs[:-120]


class PluginManager:
    """Manages optional downloadable plugins inside `./data/plugins/`."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self._config_dir = config_dir
        self._lock = threading.Lock()
        self._tasks: dict[str, PluginTaskState] = {
            pid: PluginTaskState(plugin_id=pid) for pid in PLUGIN_SPECS
        }
        self._threads: dict[str, threading.Thread] = {}

    @property
    def plugins_root(self) -> Path:
        return get_plugins_root(self._config_dir)

    def _get_state(self, plugin_id: str) -> PluginTaskState:
        if plugin_id not in PLUGIN_SPECS:
            raise KeyError(f"未知插件: {plugin_id}")
        return self._tasks[plugin_id]

    def list_plugins(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with self._lock:
            for pid, spec in PLUGIN_SPECS.items():
                if not is_plugin_supported_on_platform(spec):
                    continue
                st = self._tasks[pid]
                source = get_plugin_source(pid, self._config_dir)
                meta = read_plugin_metadata(pid, self._config_dir)
                pdir = get_plugin_dir(pid, self._config_dir)
                size_bytes = _compute_dir_size(pdir) if source == "plugin" else 0

                effective_status = st.status
                if st.status != "installing":
                    if source != "none":
                        effective_status = "installed"
                    elif st.status == "installed":
                        effective_status = "idle"

                items.append(
                    {
                        "id": spec.id,
                        "supported": True,
                        "installed": source != "none",
                        "source": source,
                        "can_uninstall": source == "plugin" and st.status != "installing",
                        "supports_gpu_option": spec.supports_gpu_option
                        and sys.platform in {"win32", "linux"},
                        "gpu_enabled": bool(meta.get("gpu")) if meta else False,
                        "approx_size_mb": spec.approx_size_mb,
                        "approx_gpu_size_mb": spec.approx_gpu_size_mb,
                        "size_bytes": size_bytes,
                        "status": effective_status,
                        "progress": 1.0 if effective_status == "installed" else st.progress,
                        "message": st.message,
                        "error": st.error,
                        "logs": list(st.logs[-40:]),
                    }
                )
        return items

    def start_install(
        self,
        plugin_id: str,
        mirror: str = "tsinghua",
        gpu: bool = False,
    ) -> dict[str, Any]:
        spec = PLUGIN_SPECS.get(plugin_id)
        if spec is None:
            raise KeyError(f"未知插件: {plugin_id}")
        if not is_plugin_supported_on_platform(spec):
            raise ValueError(f"当前操作系统不支持插件 {plugin_id}")

        mirror_key = mirror if mirror in PYPI_MIRRORS else "tsinghua"
        with self._lock:
            st = self._tasks[plugin_id]
            if st.status == "installing":
                raise RuntimeError(f"插件 {plugin_id} 正在安装中，请稍候")
            st.status = "installing"
            st.progress = 0.02
            st.message = "正在准备安装环境..."
            st.error = ""
            st.logs = []
            st.cancel_event = threading.Event()

            t = threading.Thread(
                target=self._install_worker,
                args=(spec, mirror_key, bool(gpu and spec.supports_gpu_option)),
                name=f"mimisub-plugin-install-{plugin_id}",
                daemon=True,
            )
            self._threads[plugin_id] = t
            t.start()

        return self.get_plugin_info(plugin_id)

    def get_plugin_info(self, plugin_id: str) -> dict[str, Any]:
        for item in self.list_plugins():
            if item["id"] == plugin_id:
                return item
        raise KeyError(f"插件 {plugin_id} 在当前平台不可用")

    def cancel_install(self, plugin_id: str) -> bool:
        with self._lock:
            st = self._get_state(plugin_id)
            if st.status != "installing":
                return False
            st.cancel_event.set()
            st.message = "正在取消安装..."
            return True

    def uninstall_plugin(self, plugin_id: str) -> dict[str, Any]:
        spec = PLUGIN_SPECS.get(plugin_id)
        if spec is None:
            raise KeyError(f"未知插件: {plugin_id}")
        with self._lock:
            st = self._tasks[plugin_id]
            if st.status == "installing":
                raise RuntimeError("该插件正在安装中，请先取消后再卸载")
            pdir = get_plugin_dir(plugin_id, self._config_dir)
            if pdir.exists():
                shutil.rmtree(pdir, ignore_errors=True)
            st.status = "idle"
            st.progress = 0.0
            st.message = ""
            st.error = ""
            st.logs = []
        return self.get_plugin_info(plugin_id)

    def _update(
        self,
        plugin_id: str,
        *,
        progress: float | None = None,
        message: str | None = None,
        log: str | None = None,
    ) -> None:
        with self._lock:
            st = self._tasks[plugin_id]
            if progress is not None:
                st.progress = progress
            if message is not None:
                st.message = message
            if log:
                st.append_log(log)

    def _ensure_uv_binary(
        self,
        plugin_id: str,
        mirror_cfg: dict[str, str],
        cancel_event: threading.Event,
    ) -> Path:
        """Locate system `uv` or download standalone portable `uv` into `./data/plugins/bin`."""
        exe_name = "uv.exe" if sys.platform == "win32" else "uv"
        local_uv = self.plugins_root / "bin" / exe_name
        if local_uv.is_file():
            return local_uv

        found = shutil.which("uv")
        if found:
            self._update(plugin_id, progress=0.15, log=f"复用系统已安装的 uv: {found}")
            return Path(found)

        # Download standalone uv wheel (~15 MB) from mirror (with fallback to official PyPI)
        simple_urls = [mirror_cfg["index_url"].rstrip("/") + "/uv/"]
        official_simple = PYPI_MIRRORS["pypi"]["index_url"].rstrip("/") + "/uv/"
        if official_simple not in simple_urls:
            simple_urls.append(official_simple)

        last_err: Exception | None = None
        for idx_url in simple_urls:
            if cancel_event.is_set():
                raise InterruptedError("用户已取消安装")
            try:
                self._update(
                    plugin_id,
                    progress=0.06,
                    message="正在获取轻量插件安装器 (uv)...",
                    log=f"查询索引: {idx_url}",
                )
                with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                    resp = client.get(idx_url)
                    resp.raise_for_status()
                    whl_name, whl_url = _select_uv_wheel_url(resp.text, str(resp.url))
                    self._update(
                        plugin_id,
                        progress=0.10,
                        message=f"正在下载插件安装器 ({whl_name})...",
                        log=f"下载: {whl_url}",
                    )
                    buf = io.BytesIO()
                    with client.stream("GET", whl_url) as stream:
                        stream.raise_for_status()
                        total = int(stream.headers.get("content-length") or 0)
                        got = 0
                        for chunk in stream.iter_bytes(chunk_size=128 * 1024):
                            if cancel_event.is_set():
                                raise InterruptedError("用户已取消安装")
                            buf.write(chunk)
                            got += len(chunk)
                            if total > 0:
                                pct = 0.10 + 0.12 * min(1.0, got / total)
                                self._update(plugin_id, progress=pct)

                buf.seek(0)
                local_uv.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(buf) as zf:
                    target_member = next(
                        (
                            name
                            for name in zf.namelist()
                            if name.endswith(f"/scripts/{exe_name}") or name == exe_name
                        ),
                        None,
                    )
                    if not target_member:
                        raise RuntimeError(f"uv wheel 中未找到 {exe_name}")
                    tmp_uv = local_uv.with_suffix(".tmp")
                    tmp_uv.write_bytes(zf.read(target_member))
                    if sys.platform != "win32":
                        tmp_uv.chmod(
                            tmp_uv.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                        )
                    tmp_uv.replace(local_uv)

                self._update(
                    plugin_id,
                    progress=0.22,
                    log=f"插件安装器已就绪: {local_uv}",
                )
                return local_uv
            except InterruptedError:
                raise
            except Exception as exc:
                last_err = exc
                self._update(plugin_id, log=f"从 {idx_url} 获取失败，尝试备用源: {exc}")

        raise RuntimeError(f"无法下载插件安装器 uv: {last_err}")

    def _install_worker(self, spec: PluginSpec, mirror_key: str, gpu: bool) -> None:
        plugin_id = spec.id
        st = self._tasks[plugin_id]
        cancel_event = st.cancel_event
        mirror_cfg = PYPI_MIRRORS[mirror_key]
        pdir = get_plugin_dir(plugin_id, self._config_dir)
        venv_dir = pdir / ".venv"

        def _is_cancelled() -> bool:
            return cancel_event.is_set()

        def _on_line(line: str) -> None:
            self._update(plugin_id, log=line)

        try:
            self.plugins_root.mkdir(parents=True, exist_ok=True)
            uv_bin = self._ensure_uv_binary(plugin_id, mirror_cfg, cancel_event)

            if _is_cancelled():
                raise InterruptedError("用户已取消安装")

            uv_env = os.environ.copy()
            uv_env["PYTHONUTF8"] = "1"
            uv_env["UV_PYTHON_INSTALL_DIR"] = str(self.plugins_root / "python")
            uv_env["UV_CACHE_DIR"] = str(self.plugins_root / "cache")
            if mirror_cfg.get("python_mirror"):
                uv_env["UV_PYTHON_INSTALL_MIRROR"] = mirror_cfg["python_mirror"]

            # 1. Create isolated plugin Python 3.11 venv (auto-downloads Python if needed)
            self._update(
                plugin_id,
                progress=0.28,
                message="正在初始化独立插件运行环境 (Python 3.11)...",
            )
            pdir.mkdir(parents=True, exist_ok=True)
            venv_cmd = [str(uv_bin), "venv", str(venv_dir), "--python", "3.11", "--clear"]
            proc = run_subprocess(
                venv_cmd,
                cancel_check=_is_cancelled,
                on_stdout_line=_on_line,
                on_stderr_line=_on_line,
                env=uv_env,
            )
            if proc.returncode != 0 and uv_env.get("UV_PYTHON_INSTALL_MIRROR"):
                # Retry once with official python-build-standalone if mirror missed a build
                self._update(plugin_id, log="镜像初始化 Python 失败，尝试官方源重试...")
                retry_env = {**uv_env}
                retry_env.pop("UV_PYTHON_INSTALL_MIRROR", None)
                proc = run_subprocess(
                    venv_cmd,
                    cancel_check=_is_cancelled,
                    on_stdout_line=_on_line,
                    on_stderr_line=_on_line,
                    env=retry_env,
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"创建插件运行环境失败 (code={proc.returncode}): "
                    f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                )

            venv_py = _venv_python_path(venv_dir)
            if not venv_py.is_file():
                raise RuntimeError(f"插件环境创建异常：未找到 {venv_py}")

            # 2. Install plugin packages into isolated venv
            self._update(
                plugin_id,
                progress=0.45,
                message=f"正在下载并安装 {plugin_id} 插件依赖（视网速约需 1–3 分钟）...",
            )
            index_url = mirror_cfg["index_url"]

            if plugin_id == "demucs" and sys.platform in {"win32", "linux"}:
                torch_idx = PYTORCH_CU124_INDEX if gpu else PYTORCH_CPU_INDEX
                self._update(
                    plugin_id,
                    progress=0.48,
                    message=f"正在安装 PyTorch ({'CUDA GPU' if gpu else 'CPU'})...",
                )
                p1 = run_subprocess(
                    [
                        str(uv_bin),
                        "pip",
                        "install",
                        "--python",
                        str(venv_py),
                        "--no-cache",
                        "--index-url",
                        torch_idx,
                        "--extra-index-url",
                        index_url,
                        "--index-strategy",
                        "unsafe-best-match",
                        "torch>=2.2.0",
                        "torchaudio>=2.2.0",
                    ],
                    cancel_check=_is_cancelled,
                    on_stdout_line=_on_line,
                    on_stderr_line=_on_line,
                    env=uv_env,
                )
                if p1.returncode != 0:
                    raise RuntimeError(
                        f"安装 PyTorch 失败: {(p1.stderr or p1.stdout).strip()[-400:]}"
                    )
                self._update(plugin_id, progress=0.72, message="正在安装 Demucs 人声分离组件...")
                p2 = run_subprocess(
                    [
                        str(uv_bin),
                        "pip",
                        "install",
                        "--python",
                        str(venv_py),
                        "--no-cache",
                        "--index-url",
                        index_url,
                        "demucs>=4.0.1",
                    ],
                    cancel_check=_is_cancelled,
                    on_stdout_line=_on_line,
                    on_stderr_line=_on_line,
                    env=uv_env,
                )
                if p2.returncode != 0:
                    raise RuntimeError(
                        f"安装 Demucs 失败: {(p2.stderr or p2.stdout).strip()[-400:]}"
                    )
            else:
                pkgs = list(spec.packages)
                if gpu and spec.gpu_packages:
                    pkgs.extend(spec.gpu_packages)
                p_inst = run_subprocess(
                    [
                        str(uv_bin),
                        "pip",
                        "install",
                        "--python",
                        str(venv_py),
                        "--no-cache",
                        "--index-url",
                        index_url,
                        *pkgs,
                    ],
                    cancel_check=_is_cancelled,
                    on_stdout_line=_on_line,
                    on_stderr_line=_on_line,
                    env=uv_env,
                )
                if p_inst.returncode != 0:
                    raise RuntimeError(
                        f"安装 {plugin_id} 失败: {(p_inst.stderr or p_inst.stdout).strip()[-400:]}"
                    )

            # 3. Verify import & probe CUDA device count inside the installed plugin venv
            self._update(plugin_id, progress=0.92, message="正在校验插件完整性...")
            verify_code = (
                f"import {spec.import_name}, json; "
                "cnt = 0\n"
                "try:\n"
                "    import ctranslate2; cnt = int(ctranslate2.get_cuda_device_count())\n"
                "except Exception:\n"
                "    try:\n"
                "        import torch\n"
                "        cnt = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0\n"
                "    except Exception:\n"
                "        cnt = 0\n"
                "print(json.dumps({'cuda_gpu_count': cnt}))"
            )
            p_check = run_subprocess(
                [str(venv_py), "-c", verify_code],
                timeout=60.0,
                cancel_check=_is_cancelled,
                env=build_plugin_subprocess_env(plugin_id, self._config_dir),
            )
            if p_check.returncode != 0:
                raise RuntimeError(
                    f"插件校验失败: {(p_check.stderr or p_check.stdout).strip()[-400:]}"
                )

            cuda_count = 0
            try:
                last_line = p_check.stdout.strip().splitlines()[-1]
                cuda_count = int(json.loads(last_line).get("cuda_gpu_count", 0))
            except Exception:
                cuda_count = 0

            meta = {
                "id": plugin_id,
                "installed_at": time.time(),
                "mirror": mirror_key,
                "gpu": gpu,
                "cuda_gpu_count": cuda_count,
                "packages": list(spec.packages) + (list(spec.gpu_packages) if gpu else []),
            }
            (pdir / "plugin.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            with self._lock:
                st.status = "installed"
                st.progress = 1.0
                st.message = "安装完成，已可立即使用！"
                st.error = ""
                st.append_log(f"[完成] {plugin_id} 插件安装成功 (CUDA GPUs: {cuda_count})")

        except InterruptedError:
            shutil.rmtree(pdir, ignore_errors=True)
            with self._lock:
                st.status = "cancelled"
                st.progress = 0.0
                st.message = "已取消安装"
                st.error = ""
        except Exception as exc:
            shutil.rmtree(pdir, ignore_errors=True)
            with self._lock:
                st.status = "error"
                st.progress = 0.0
                st.message = "安装失败"
                st.error = str(exc)
                st.append_log(f"[错误] {exc}")
