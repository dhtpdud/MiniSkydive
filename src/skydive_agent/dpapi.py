"""Encryption with the key Windows keeps for the signed-in user account."""
from __future__ import annotations

import ctypes
import sys

MAGIC = bytes.fromhex("01000000d08c9ddf0115d1118c7a00c04fc297eb")  # what `dpapi` makes always starts with this


class _DataBlob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def dpapi(data: bytes, *, protect: bool) -> bytes:
    """Encrypt or decrypt. Windows only. Raises OSError, e.g. for data of another account."""
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    src, out = _DataBlob(len(data), ctypes.create_string_buffer(data, len(data))), _DataBlob()
    if not call(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(out)):  # 1: never open a dialog
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        ctypes.WinDLL("kernel32").LocalFree(out.data)


def seal(data: bytes) -> bytes:
    """What to write to disk: encrypted on Windows. Raises OSError rather than return it in plain text."""
    return dpapi(data, protect=True) if sys.platform == "win32" else data


def unseal(data: bytes) -> bytes:
    """Undo `seal`. Data that is not encrypted, as from an older version, comes back as it is."""
    if not data.startswith(MAGIC):
        return data
    if sys.platform != "win32":
        raise OSError("encrypted by Windows")
    return dpapi(data, protect=False)
