"""Download the released checkpoint and verify it byte-for-byte.

The 94 MB of weights are not in git (they would bloat every clone). They are a
GitHub Release asset instead, pinned here by SHA-256 so a corrupted or swapped
download fails loudly instead of silently degrading predictions::

    python scripts/download_weights.py
    python scripts/download_weights.py --force   # re-download
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = PROJECT / "models" / "resnet50_xray.pth"

RELEASE_TAG = "v1.0.0"
ASSET = "resnet50_xray.pth"
SHA256 = "c8294a2229e2b36ba5f81fdfdb648cfc8091fce6a2622b44f2c0032cc26118f9"
URL = f"https://github.com/momingaaaaaa/medical-xray-cv/releases/download/{RELEASE_TAG}/{ASSET}"


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "medical-xray-cv"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        total = int(response.headers.get("content-length") or 0)
        seen = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            seen += len(chunk)
            if total:
                pct = 100.0 * seen / total
                sys.stdout.write(f"\r  {seen / 1e6:6.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)")
                sys.stdout.flush()
    sys.stdout.write("\n")
    partial.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--sha256", default=SHA256)
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args(argv)

    if args.dest.exists() and not args.force:
        actual = sha256_of(args.dest)
        if actual == args.sha256:
            print(f"checkpoint already present and verified: {args.dest}")
            return 0
        print(f"checksum mismatch on existing file ({actual[:12]}…), re-downloading")

    print(f"downloading {args.url}")
    try:
        download(args.url, args.dest)
    except Exception as exc:  # noqa: BLE001 - a clear message beats a traceback
        print(f"\ndownload failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "If you are behind a proxy, export HTTPS_PROXY=http://127.0.0.1:<port> and retry.",
            file=sys.stderr,
        )
        return 1

    actual = sha256_of(args.dest)
    if actual != args.sha256:
        print(f"CHECKSUM MISMATCH\nexpected {args.sha256}\nactual   {actual}", file=sys.stderr)
        return 1
    print(f"verified sha256 {actual[:16]}…  ->  {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
