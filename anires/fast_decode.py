"""Fast JPEG decoding via system libturbojpeg with PIL fallback for PNG/WebP."""
import ctypes
from pathlib import Path
import threading

import numpy as np
from PIL import Image

_TJPF_RGB = 0
_TJFLAG_FASTUPSAMPLE = 256
_TJFLAG_FASTDCT = 2048

_tls = threading.local()
_lib = None
_lib_checked = False


def _load_turbojpeg():
    global _lib, _lib_checked
    if _lib_checked:
        return _lib
    _lib_checked = True
    try:
        lib = ctypes.CDLL("/usr/lib/libturbojpeg.so.0")
        lib.tjInitDecompress.restype = ctypes.c_void_p
        lib.tjInitDecompress.argtypes = []
        lib.tjDestroy.argtypes = [ctypes.c_void_p]
        lib.tjDestroy.restype = ctypes.c_int
        lib.tjDecompressHeader3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.tjDecompressHeader3.restype = ctypes.c_int
        lib.tjDecompress2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.tjDecompress2.restype = ctypes.c_int
        _lib = lib
    except OSError:
        _lib = None
    return _lib


def _get_handle():
    lib = _load_turbojpeg()
    if lib is None:
        return None, None
    handle = getattr(_tls, "tj_handle", None)
    if handle is None:
        handle = lib.tjInitDecompress()
        _tls.tj_handle = handle
    return lib, handle


def decode_jpeg_rgb(path):
    """Decode a JPEG file directly to an (H, W, 3) uint8 RGB numpy array."""
    lib, handle = _get_handle()
    if lib is None or not handle:
        return None
    data = Path(path).read_bytes()
    w = ctypes.c_int(0)
    h = ctypes.c_int(0)
    subsamp = ctypes.c_int(0)
    colorspace = ctypes.c_int(0)
    rc = lib.tjDecompressHeader3(
        handle, data, len(data),
        ctypes.byref(w), ctypes.byref(h),
        ctypes.byref(subsamp), ctypes.byref(colorspace),
    )
    if rc != 0 or w.value <= 0 or h.value <= 0:
        return None
    out = np.empty((h.value, w.value, 3), dtype=np.uint8)
    rc = lib.tjDecompress2(
        handle, data, len(data),
        out.ctypes.data_as(ctypes.c_void_p),
        w.value, 0, h.value, _TJPF_RGB, 0,
    )
    if rc != 0:
        return None
    return out


def load_rgb_array(path, high_bit_depth=False):
    """Fast RGB uint8 numpy loader: libturbojpeg for JPEG, PIL fallback otherwise."""
    p = Path(path)
    if not high_bit_depth and p.suffix.lower() in (".jpg", ".jpeg"):
        arr = decode_jpeg_rgb(p)
        if arr is not None:
            return arr
    if high_bit_depth:
        from .pairs import load_rgb
        return np.asarray(load_rgb(p, True))
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))
