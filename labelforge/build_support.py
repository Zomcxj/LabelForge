# 构建期辅助：统一打包产物里的 MSVC 运行时版本。

MSVC_RUNTIME_NAMES = frozenset({
    'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'concrt140.dll',
    'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
    'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll',
})


def _file_version(path):
    # DLL 的 (fileVersionMS, fileVersionLS)；读不出来返回 (0, 0)。
    try:
        from PyInstaller.utils.win32.versioninfo import (
            read_version_info_from_executable,
        )
        ffi = read_version_info_from_executable(path).ffi
        return int(ffi.fileVersionMS), int(ffi.fileVersionLS)
    except Exception:
        return 0, 0


def candidate_dirs():
    # 解释器自带的运行时目录。
    import os
    import sys

    return [
        os.path.join(sys.prefix, 'Library', 'bin'),
        os.path.join(os.path.dirname(sys.executable), 'Library', 'bin'),
        sys.prefix,
        os.path.dirname(sys.executable),
    ]


def unify_msvc_runtime(binaries, extra_dirs=None):
    # 把 TOC 里同名的 MSVC 运行时统一成版本最高的那一份。
    import os

    entries = list(binaries)
    pool = list(candidate_dirs() if extra_dirs is None else extra_dirs)
    for dest, src, _code in entries:
        if os.path.basename(dest).lower() in MSVC_RUNTIME_NAMES:
            pool.append(os.path.dirname(src))

    best = {}
    for directory in pool:
        for name in MSVC_RUNTIME_NAMES:
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            version = _file_version(path)
            if version == (0, 0):
                continue
            if name not in best or version > best[name][0]:
                best[name] = (version, path)
    if not best:
        return entries

    unified = []
    for dest, src, code in entries:
        name = os.path.basename(dest).lower()
        if name in best:
            src = best[name][1]
        unified.append((dest, src, code))
    return unified
