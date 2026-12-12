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
import time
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


def _open(url: str, headers: dict[str, str], proxy: str | None, timeout: float):
    request = urllib.request.Request(url, headers=headers)
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)


def download(
    url: str,
    dest: Path,
    proxy: str | None = None,
    chunk_size: int = 8 << 20,
    retries: int = 6,
) -> None:
    """Fetch ``url`` in ranged chunks, resuming from a partial file.

    A single 94 MB request is fragile: proxies and middleboxes drop long-lived
    connections mid-stream (``SSL: UNEXPECTED_EOF_WHILE_READING``), and then the
    whole transfer is lost. Ranged chunks make the download resumable and let a
    retry cost seconds instead of minutes.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    total: int | None = None
    attempts = 0

    with partial.open("ab") as handle:
        while total is None or have < total:
            end = have + chunk_size - 1
            headers = {"User-Agent": "medical-xray-cv", "Range": f"bytes={have}-{end}"}
            try:
                with _open(url, headers, proxy, timeout=120) as response:
                    status = response.status
                    content_range = response.headers.get("Content-Range", "")
                    payload = response.read()
                if status == 200:
                    # Range unsupported: this is the whole file, restart from scratch.
                    handle.truncate(0)
                    handle.seek(0)
                    payload = payload
                    total = len(payload)
                elif "/" in content_range:
                    total = int(content_range.rsplit("/", 1)[1])
                if not payload:
                    raise OSError("server returned an empty body")
                handle.write(payload)
                handle.flush()
                have = handle.tell()
                attempts = 0
                if total:
                    pct = 100.0 * have / total
                    sys.stdout.write(f"\r  {have / 1e6:6.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)")
                    sys.stdout.flush()
            except Exception:  # noqa: BLE001 - retry below, re-raise when exhausted
                attempts += 1
                if attempts > retries:
                    raise
                sys.stdout.write(f"\n  interrupted at {have / 1e6:.1f} MB, retry {attempts}\n")
                sys.stdout.flush()
                time.sleep(min(2**attempts, 15))
    sys.stdout.write("\n")
    partial.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--sha256", default=SHA256)
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    parser.add_argument(
        "--proxy",
        default=None,
        help="HTTP(S) proxy URL, e.g. http://127.0.0.1:7888. HTTPS_PROXY also works.",
    )
    args = parser.parse_args(argv)

    if args.dest.exists() and not args.force:
        actual = sha256_of(args.dest)
        if actual == args.sha256:
            print(f"checkpoint already present and verified: {args.dest}")
            return 0
        print(f"checksum mismatch on existing file ({actual[:12]}…), re-downloading")

    print(f"downloading {args.url}")
    try:
        download(args.url, args.dest, proxy=args.proxy)
    except Exception as exc:  # noqa: BLE001 - a clear message beats a traceback
        print(f"\ndownload failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "On networks where github.com release downloads get reset, route through a proxy:\n"
            "  python scripts/download_weights.py --proxy http://127.0.0.1:7888\n"
            "or export HTTPS_PROXY=http://127.0.0.1:7888 and retry.",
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
