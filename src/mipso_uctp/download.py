"""Unduh dan ekstrak dataset Purdue pu-spr07-cs ke data/raw/.

Langkah unduh dilewati kalau zip sudah ada. Kalau jaringan gagal, user
diminta menaruh file secara manual.
"""

import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import PROJECT_ROOT, load_config, display_path


def _download(url: str, dest: Path, timeout: float) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mipso-uctp/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 16):
            f.write(chunk)
    tmp.replace(dest)


def _safe_extract(zip_path: Path, out_dir: Path) -> list[Path]:
    """Ekstrak zip, tolak entri yang keluar dari out_dir (zip-slip)."""
    out_dir = out_dir.resolve()
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (out_dir / member.filename).resolve()
            if not target.is_relative_to(out_dir):
                raise ValueError(f"Entri zip mencurigakan: {member.filename}")
            if member.is_dir():
                continue
            if not target.exists():
                zf.extract(member, out_dir)
            extracted.append(target)
    return extracted


def download_all(cfg: dict | None = None) -> list[Path]:
    cfg = cfg or load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    timeout = cfg["data"]["download_timeout_s"]

    files = []
    for src in cfg["data"]["sources"]:
        zip_path = raw_dir / src["zip_name"]
        if zip_path.exists():
            print(f"[skip] {zip_path.name} sudah ada")
        else:
            print(f"[unduh] {src['url']}")
            try:
                _download(src["url"], zip_path, timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                print(
                    f"[gagal] {e}\n"
                    f"  Unduh manual {src['url']} lalu taruh di {raw_dir}"
                )
                continue
        files += _safe_extract(zip_path, raw_dir)
    for p in files:
        print(f"  -> {display_path(p)}")
    return files
