"""Download only the MOT17 sequences LineGuard needs (used by `lineguard download-mot17`).

MOT17.zip is ~5.9 GB and holds every sequence three times (DPM/FRCNN/SDP copies
share the same frames). The server supports HTTP range requests, so this script
opens the remote zip like a local file and extracts only the selected
sequences, which is well under 1 GB.

Dataset license: CC BY-NC-SA 3.0 (https://motchallenge.net). Do not commit it.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://motchallenge.net/data/MOT17.zip"
DEFAULT_SEQUENCES = ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN")
USER_AGENT = "lineguard-downloader/0.1"


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str, block_size: int = 4 << 20) -> None:
        self.url = url
        self.block_size = block_size
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req) as resp:
            self.size = int(resp.headers["Content-Length"])
        self._buf_start = -1
        self._buf = b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req) as resp:
            return resp.read()

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        buf_end = self._buf_start + len(self._buf)
        if self._buf_start <= self.pos and self.pos + n <= buf_end:
            off = self.pos - self._buf_start
            data = self._buf[off : off + n]
        elif n >= self.block_size:
            data = self._fetch(self.pos, self.pos + n)
        else:
            end = min(self.size, self.pos + max(n, self.block_size))
            self._buf = self._fetch(self.pos, end)
            self._buf_start = self.pos
            data = self._buf[:n]
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def default_data_dir() -> Path:
    return Path(os.environ.get("LINEGUARD_DATA_DIR", "data"))


def download(out_dir: Path, sequences: tuple[str, ...], split: str = "train") -> None:
    remote = HTTPRangeFile(URL)
    print(f"Remote archive: {remote.size / 1e9:.2f} GB (reading only what is needed)")
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as zf:
        prefixes = tuple(f"MOT17/{split}/{seq}/" for seq in sequences)
        members = [m for m in zf.infolist() if m.filename.startswith(prefixes)]
        if not members:
            sys.exit(f"No members found for {sequences}")
        total = sum(m.compress_size for m in members)
        print(f"Extracting {len(members)} files ({total / 1e6:.0f} MB) to {out_dir}")
        done = 0
        for i, m in enumerate(members, 1):
            target = out_dir / m.filename
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == m.file_size:
                done += m.compress_size
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            done += m.compress_size
            if i % 100 == 0 or i == len(members):
                print(f"  {i}/{len(members)} files, {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    print("Done. Cite MOT17 (Milan et al., 2016) and respect CC BY-NC-SA 3.0.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=default_data_dir(), help="data root (default: $LINEGUARD_DATA_DIR or ./data)"
    )
    p.add_argument("--sequences", nargs="+", default=list(DEFAULT_SEQUENCES))
    args = p.parse_args(argv)
    download(args.out, tuple(args.sequences))


if __name__ == "__main__":
    main()
