"""Attach editor preferences to the pinned Viser client without changing its files."""

from __future__ import annotations

import base64
import hashlib
from importlib.metadata import version
from pathlib import Path
import re
import tempfile
import threading
from unittest.mock import patch

import viser
from viser import _viser
import zstandard


_STARTUP_LOCK = threading.Lock()
_CLIENT_HOOKS = (
    ('return KU({showStats:A,fixedDpr:n,logCamera:i,enableOrbitCrosshair:!0})',
     'return window.XgoDuckPreferences.bindDevStore(KU({showStats:A,fixedDpr:n,logCamera:i,enableOrbitCrosshair:!0}))'),
    ('case"ThemeConfigurationMessage":{i(p);return}',
     'case"ThemeConfigurationMessage":{i(window.XgoDuckPreferences.restoreTheme(p));return}'),
    ('function t4A({devSettingsStore:e}){const A=QA.useContext(St),t=e(',
     'function t4A({devSettingsStore:e}){const A=QA.useContext(St);window.XgoDuckPreferences.bindGuiStore(A.useGui,A);const t=e('),
    ('function b2({containerUuid:e}){const t=QA.useContext(St).guiActions.updateGuiProps,n=zU(50).send;function i(a,r){t(a,{value:r}),n({type:"GuiUpdateMessage",uuid:a,updates:{value:r}})}return y.jsx(va.Provider,{value:{folderDepth:0,GuiContainer:uz,messageSender:n,setValue:i}',
     'function b2({containerUuid:e}){const A=QA.useContext(St),t=A.guiActions.updateGuiProps,n=zU(50).send;function s(a){window.XgoDuckPreferences.sendGuiMessage(A,a,n)}function i(a,r){t(a,{value:r}),s({type:"GuiUpdateMessage",uuid:a,updates:{value:r}})}return y.jsx(va.Provider,{value:{folderDepth:0,GuiContainer:uz,messageSender:s,setValue:i}'),
)


def client_root() -> Path:
    """Validate the bundled client and cache an editor-owned single-file copy."""
    if version("viser") != "1.0.30":
        raise RuntimeError("动作编辑器需要 viser==1.0.30，请安装 requirements-motion-editor.txt。")
    source = (Path(viser.__file__).parent / "client/build/index.html").read_text(encoding="utf-8")
    helper = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    glass_dir = Path(__file__).parent / "motion_editor_glass"
    assets = {name: (glass_dir / name).read_bytes() for name in
              ("editor-glass.js", "editor-glass.js.LEGAL.txt")}
    digest = hashlib.sha256((source + helper + repr(_CLIENT_HOOKS)).encode())
    for name, content in assets.items():
        digest.update(name.encode())
        digest.update(content)
    cache_key = digest.hexdigest()[:20]
    root = Path(tempfile.gettempdir()) / "xgoduck-motion-editor" / cache_key
    if (root / "index.html").is_file():
        return root
    code_match = re.search(r'data-c="([^"]+)"', source)
    size_match = re.search(r'data-cs="(\d+)"', source)
    if code_match is None or size_match is None:
        raise RuntimeError("Viser 客户端格式不匹配，无法接入设置保存。")
    code = zstandard.ZstdDecompressor().decompress(base64.b64decode(code_match[1])).decode("utf-8")
    if len(code.encode()) != int(size_match[1]):
        raise RuntimeError("Viser 客户端解压长度不匹配。")
    for anchor, replacement in _CLIENT_HOOKS:
        if code.count(anchor) != 1:
            raise RuntimeError("Viser 客户端设置接口不匹配，请检查锁定版本。")
        code = code.replace(anchor, replacement)
    payload = code.encode("utf-8")
    compressed = base64.b64encode(zstandard.ZstdCompressor(level=10).compress(payload)).decode("ascii")
    source = source.replace(code_match[0], f'data-c="{compressed}"', 1)
    source = source.replace(size_match[0], f'data-cs="{len(payload)}"', 1)
    source = source.replace("</head>", f'<script>{helper}</script>'
                            '<script defer src="/editor-glass.js"></script></head>', 1)
    root.mkdir(parents=True, exist_ok=True)
    for name, content in assets.items():
        (root / name).write_bytes(content)
    # Atomic replace lets simultaneous editor starts share a complete cache.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as output:
        output.write(source)
        temporary = Path(output.name)
    temporary.replace(root / "index.html")
    return root


def create_server(**kwargs) -> viser.ViserServer:
    root = client_root()
    # Viser captures the HTTP root at startup and exposes no public override.
    # Scope the factory substitution to construction; all runtime APIs stay native.
    with _STARTUP_LOCK:
        original = _viser.infra.WebsockServer

        def websock_server(*args, **options):
            options["http_server_root"] = root
            return original(*args, **options)

        with patch.object(_viser.infra, "WebsockServer", websock_server):
            return viser.ViserServer(**kwargs)
