"""Read members of a large remote zip (store mode) by HTTP range requests, so h5py can open one .h5ad inside a 30 GB archive and
fetch only the datasets it needs. figshare download links redirect to S3 links valid for 10 s, so every block request starts again at
the figshare link (the Range header survives the redirect)."""
from __future__ import annotations

import io
import struct
import time

import urllib.request


def get_range(url, a, b, tries=6):
    """bytes a..b inclusive"""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=120) as r:
                v = r.read()
                if r.status == 206 and len(v) == b - a + 1:
                    return v
                raise IOError(f"status {r.status}, {len(v)} bytes for {b - a + 1}")
        except Exception as e:  # network hiccups: back off and retry
            if k == tries - 1:
                raise
            time.sleep(2 * 2 ** k)


def size_of(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def members(url):
    """{name: (data_offset, size)} for a store-mode zip (zip64 aware)"""
    n = size_of(url); tail = get_range(url, max(0, n - 65536), n - 1); base = max(0, n - 65536)
    i = tail.rfind(b"PK\x05\x06"); cd_n, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    j = tail.rfind(b"PK\x06\x07")
    if j >= 0 and (cd_off == 0xFFFFFFFF or cd_n == 0xFFFF):
        z64 = struct.unpack("<Q", tail[j + 8:j + 16])[0]; rec = get_range(url, z64, z64 + 55)
        cd_n, cd_size, cd_off = struct.unpack("<Q", rec[32:40])[0], struct.unpack("<Q", rec[40:48])[0], struct.unpack("<Q", rec[48:56])[0]
    cd = tail[cd_off - base:cd_off - base + cd_size] if cd_off >= base else get_range(url, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10:p + 12])[0]; csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34]); lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nl].decode(); ex = cd[p + 46 + nl:p + 46 + nl + el]; q = 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4]); body = ex[q + 4:q + 4 + hl]
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), body[:hl // 8 * 8])); k = 0
                if usz == 0xFFFFFFFF: usz = vals[k]; k += 1
                if csz == 0xFFFFFFFF: csz = vals[k]; k += 1
                if lho == 0xFFFFFFFF: lho = vals[k]; k += 1
            q += 4 + hl
        assert meth == 0, f"{name}: not stored (method {meth})"
        h = get_range(url, lho, lho + 29); lnl, lel = struct.unpack("<HH", h[26:30])
        out[name] = (lho + 30 + lnl + lel, usz); p += 46 + nl + el + cl
    return out


class RangeFile(io.RawIOBase):
    """read-only file object over bytes [off, off+size) of a remote file, with an LRU block cache"""

    def __init__(self, url, off, size, block=8 << 20, keep=48):
        self.url, self.off, self.size, self.block, self.keep, self.pos, self.cache, self.fetched = url, off, size, block, keep, 0, {}, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, p, whence=0):
        self.pos = p if whence == 0 else self.pos + p if whence == 1 else self.size + p
        return self.pos

    def _blk(self, k):
        if k in self.cache:
            v = self.cache.pop(k); self.cache[k] = v; return v
        a = k * self.block; b = min(self.size, a + self.block) - 1
        v = get_range(self.url, self.off + a, self.off + b); self.fetched += len(v); self.cache[k] = v
        while len(self.cache) > self.keep:
            self.cache.pop(next(iter(self.cache)))
        return v

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        got, mv = 0, memoryview(buf)
        while got < n:
            k, r = divmod(self.pos + got, self.block); v = self._blk(k); m = min(n - got, len(v) - r)
            mv[got:got + m] = v[r:r + m]; got += m
        self.pos += n
        return n
