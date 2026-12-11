# 诊断探针：追踪标注 JSON 的写入与删除（临时排查工具，不是产品功能）。
import os
import traceback

from .exception_hook import _write_log

_ON = None


def _on():
    global _ON
    if _ON is None:
        value = os.environ.get('LABELFORGE_TRACE_JSON',
                               os.environ.get('PASTELABEL_TRACE_JSON', ''))
        _ON = value == '1'
    return _ON


def _shapes_count(json_path):
    try:
        import json
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        shapes = data.get('shapes')
        return len(shapes) if isinstance(shapes, list) else None
    except Exception:
        return None


def trace(where, json_path, **extra):
    # 记一条 sidecar 相关的事件（只有开启时才写）。
    if not _on():
        return
    exists = os.path.exists(json_path) if json_path else None
    n = _shapes_count(json_path) if exists else None
    detail = ' '.join(f'{k}={v}' for k, v in extra.items())
    _write_log(
        f"[JSONTRACE] {where} path={json_path} exists={exists} shapes={n} {detail}")


def trace_delete(where, json_path, survived):
    if not _on():
        return
    stack = ' <- '.join(
        f"{os.path.basename(fr.filename)}:{fr.lineno}"
        for fr in traceback.extract_stack()[:-1][-6:]
    )
    _write_log(
        f"[JSONTRACE] {where} path={json_path} "
        f"实际是否删掉={survived} 调用栈={stack}")


def trace_load_result(index, image_path, memory_boxes, from_cache):
    if not _on():
        return
    json_path = f"{os.path.splitext(image_path)[0]}.json" if image_path else None
    disk = _shapes_count(json_path) if json_path and os.path.exists(json_path) else None
    flag = ''
    if isinstance(disk, int) and disk > 0 and memory_boxes == 0:
        flag = '  磁盘有框但内存为 0（缓存与文件不一致）'
    _write_log(
        f"[JSONTRACE] 读框 index={index} 磁盘shapes={disk} "
        f"内存框数={memory_boxes} 来自缓存={from_cache}{flag}")
