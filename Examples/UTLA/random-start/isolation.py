"""Linux Landlock restrictions for a trainer with a traces-only input package."""
import ctypes
import os
from pathlib import Path
import platform
import sys


def restrict(package, output, runtime):
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError(f'Landlock ABI>=3 required, available={abi}')
    read = (1 << 2) | (1 << 3)
    all_access = (1 << 15) - 1
    # Execution is not needed after imports; allow it only in runtime paths.
    class Ruleset(ctypes.Structure):
        _fields_ = [('handled_access_fs', ctypes.c_uint64)]
    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]
    config = Ruleset(all_access)
    fd = libc.syscall(444, ctypes.byref(config), ctypes.sizeof(config), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'create Landlock ruleset')
    rules = [(Path(p), read | 1) for p in ['/usr', '/lib', '/lib64', '/etc', '/proc', '/sys', runtime, sys.base_prefix]]
    rules += [(Path('/dev'), all_access), (Path(package), read), (Path(output), all_access)]
    installed = []
    try:
        for path, access in rules:
            if not path.exists():
                continue
            path = path.resolve()
            handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                entry = Beneath(access, handle)
                if libc.syscall(445, fd, 1, ctypes.byref(entry), 0) < 0:
                    raise OSError(ctypes.get_errno(), f'add Landlock rule for {path}')
            finally:
                os.close(handle)
            installed.append(str(path))
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), 'enforce Landlock restrictions')
    finally:
        os.close(fd)
    return {'landlock_abi': int(abi), 'allowed_roots': installed}
