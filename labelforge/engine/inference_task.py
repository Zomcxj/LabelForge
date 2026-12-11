# 推理任务的配置校验、模型装配与批量执行。
import os
import time
from typing import Dict, List, NamedTuple, Optional

from labelforge.engine.onnx_inference import (
    DEFAULT_CONF, DEFAULT_IOU, DEFAULT_INPUT_SIZE,
    MAX_IOU, MAX_SCORE, MIN_IOU, MIN_SCORE,
    InferenceError, OnnxDetector, SUPPORTED_FORMATS,
)

SOURCE_KEY = "inference"


class ImageResult(NamedTuple):
    # 一张图的推理结果。
    index: int
    path: str
    boxes: List[dict]
    error: Optional[str] = None
    width: int = 0
    height: int = 0


def _normalize_window_spec(raw):
    # 窗口参数：w/h/overlap 三个整数，坏尺寸整份丢弃。
    if not isinstance(raw, dict) or not raw:
        return {}
    out = {}
    for key in ("w", "h", "overlap"):
        if key not in raw:
            return {}
        try:
            value = int(raw[key])
        except (TypeError, ValueError):
            return {}
        if value < 0 or (key != "overlap" and value <= 0):
            return {}
        out[key] = value
    return out


def normalize_settings(settings):
    # 把界面/配置里的原始值规整成可用的模型配置，越界值钳到合法范围。
    from labelforge.engine.onnx_tasks import SUPPORTED_TASKS

    settings = dict(settings or {})
    fmt = str(settings.get("output_format") or "auto").strip().lower()
    if fmt not in ("auto",) + SUPPORTED_FORMATS:
        fmt = "auto"
    task = str(settings.get("task") or "auto").strip().lower()
    if task not in ("auto",) + tuple(SUPPORTED_TASKS):
        task = "auto"
    size = settings.get("input_size")
    if size:
        try:
            size = (int(size[0]), int(size[1]))
        except (TypeError, ValueError, IndexError):
            size = None
        else:
            if size[0] <= 0 or size[1] <= 0:
                size = None
    else:
        size = None
    providers = settings.get("providers") or None
    if providers is not None:
        providers = [str(p) for p in providers if str(p).strip()] or None
    return {
        "model_path": str(settings.get("model_path") or ""),
        "class_names_path": str(settings.get("class_names_path") or ""),
        "output_format": fmt,
        "task": task,
        "conf_threshold": _clamp_float(settings.get("conf_threshold"), DEFAULT_CONF, MIN_SCORE, MAX_SCORE),
        "iou_threshold": _clamp_float(settings.get("iou_threshold"), DEFAULT_IOU, MIN_IOU, MAX_IOU),
        "input_size": size,
        "providers": providers,
        "class_filter": [str(c) for c in (settings.get("class_filter") or [])],
        "replace_auto": bool(settings.get("replace_auto", False)),
        "window_spec": _normalize_window_spec(settings.get("window_spec")),
    }


def _clamp_float(value, default, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(low, min(high, number))


def validate_settings(settings):
    # 返回错误文案；配置可用时返回 None。
    settings = normalize_settings(settings)
    path = settings["model_path"]
    if not path:
        return "请选择 ONNX 模型文件"
    if not os.path.isfile(path):
        return f"模型文件不存在: {path}"
    if path.lower().endswith(".onnx") is False:
        return "模型文件必须是 .onnx"
    names = settings["class_names_path"]
    if names and not os.path.isfile(names):
        return f"类别文件不存在: {names}"
    return None


def model_class_names(session):
    # 从 ONNX 元数据里取类别表，取不到返回空表。
    from labelforge.engine.onnx_inference import metadata_class_names
    return metadata_class_names(session)


def sidecar_class_names_path(model_path):
    # 模型同级目录的同名类别表：模型.onnx → 模型.txt。
    return f"{os.path.splitext(model_path)[0]}.txt"


def resolve_class_names(model_path, session, read_names=None):
    # 解析类别名，返回 (names, source)。
    from labelforge.engine.onnx_inference import metadata_class_names, read_class_names

    path = sidecar_class_names_path(model_path)
    if os.path.isfile(path):
        names = (read_names or read_class_names)(path)
        if names:
            return names, "file"
    names = metadata_class_names(session)
    if names:
        return names, "metadata"
    return [], "missing"


def write_class_names(path, names):
    # 把类别名写成一行一个的 txt；失败返回 False。
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(str(name) for name in names) + "\n")
    except OSError:
        return False
    return True


def build_detector(settings, read_names=None):
    # 按配置装配 OnnxDetector；类别表优先用文件，其次用模型元数据。
    from labelforge.engine.onnx_inference import read_class_names

    settings = normalize_settings(settings)
    names = []
    if settings["class_names_path"]:
        names = (read_names or read_class_names)(settings["class_names_path"])
    return OnnxDetector(
        settings["model_path"],
        class_names=names,
        output_format=settings["output_format"],
        conf_threshold=settings["conf_threshold"],
        iou_threshold=settings["iou_threshold"],
        input_size=settings["input_size"],
        providers=settings["providers"],
        task=settings["task"],
    )


def class_label_of(box):
    # box 的类别名归属。
    if not isinstance(box, dict):
        return ""
    owner = box.get("pose_class")
    if owner:
        return str(owner)
    flags = box.get("flags")
    if isinstance(flags, dict) and flags.get("pose_class"):
        return str(flags["pose_class"])
    return str(box.get("label") or "")


def filter_by_class(boxes, class_filter):
    # 按类别名白名单过滤。
    if class_filter is None:
        return list(boxes)
    allowed = {str(c) for c in class_filter if str(c).strip()}
    return [b for b in boxes if class_label_of(b) in allowed]


def is_auto_box(box):
    flags = box.get("flags")
    return isinstance(flags, dict) and bool(flags.get(SOURCE_KEY))


def is_paste_box(box):
    flags = box.get("flags")
    return isinstance(flags, dict) and bool(flags.get("paste"))


def merge_boxes(existing, detected, replace_auto=False, class_filter=None):
    # 把推理结果并入现有标注。
    kept = []
    for box in existing or []:
        if is_paste_box(box):
            # 贴图不是检测框：覆盖与类别筛选都不该动它
            kept.append(box)
            continue
        if replace_auto:
            # 覆盖 = 本图检测框整体重做，人工框与自动框一并清除
            continue
        # 未覆盖时只做严格筛选：只清推理框，人工框无论类别都保留
        if (class_filter is not None and is_auto_box(box)
                and class_label_of(box) not in class_filter):
            continue
        kept.append(box)
    # 切点必须取实际保留下来的原有标注数，不能取 len(existing)：
    # 覆盖模式与类别筛选都会丢掉原有框，用原长度当切点会让前几个新结果
    split_index = len(kept)
    for box in detected or []:
        merged = dict(box)
        flags = dict(merged.get("flags") or {})
        flags[SOURCE_KEY] = True
        merged["flags"] = flags
        kept.append(merged)
    return _remap_pose_groups(kept, split_index)


def _remap_pose_groups(boxes, split_index):
    # 给本次新并入的 pose 实例分配不冲突的 group_id。
    split_index = max(0, min(int(split_index), len(boxes)))
    used = set()
    for box in boxes[:split_index]:
        gid = box.get("group_id")
        if isinstance(gid, int) and not isinstance(gid, bool):
            used.add(gid)
    next_id = (max(used) + 1) if used else 1
    mapping = {}
    out = list(boxes[:split_index])
    for box in boxes[split_index:]:
        item = dict(box)
        tag = item.pop("pose_group", None)
        if tag is not None:
            if tag not in mapping:
                while next_id in used:
                    next_id += 1
                mapping[tag] = next_id
                used.add(next_id)
                next_id += 1
            item["group_id"] = mapping[tag]
        out.append(item)
    return out


def mark_auto_boxes(boxes):
    # 给推理结果打来源标记，保持其它 flags 不变。
    out = []
    for box in boxes or []:
        item = dict(box)
        flags = dict(item.get("flags") or {})
        flags[SOURCE_KEY] = True
        item["flags"] = flags
        out.append(item)
    return out


def detect_in_scope(rgb, detector, resize_fn, scope, conf_threshold=None):
    # 按范围跑一张图：全图 / 滑窗 / ROI / ROI+滑窗，返回原图坐标的框。
    from .inference_scope import (
        MODE_ROI, MODE_WINDOW,
        iter_regions, iter_windows, merge_scope_results, region_bbox,
        region_contains_box_center,
    )

    def _detect(target):
        if conf_threshold is None:
            return detector.detect(target, resize_fn)
        return detector.detect(target, resize_fn,
                               conf_threshold=conf_threshold)

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    mode = scope.get("mode")
    windows = None
    if mode == MODE_WINDOW:
        windows = iter_windows(width, height, scope.get("windows") or {})

    if mode == MODE_ROI:
        regions = iter_regions(scope.get("regions"), (width, height))
        chunks = []
        for region in regions:
            x1, y1, x2, y2 = region.bbox
            crop, ox, oy = _masked_crop(rgb, region, x1, y1, x2, y2)
            boxes = _detect(crop)
            chunks.append((ox, oy, boxes))
        merged = merge_scope_results(chunks, _scope_iou(detector),
                                    image_size=(width, height),
                                    containment=_containment(scope))
        return [b for b in merged
                if any(region_contains_box_center(r, b) for r in regions)]

    if mode == MODE_WINDOW:
        chunks = []
        for wx, wy, ww, wh in windows:
            crop = rgb[wy:wy + wh, wx:wx + ww]
            chunks.append((wx, wy, _detect(crop)))
        return merge_scope_results(chunks, _scope_iou(detector),
                                   image_size=(width, height),
                                   containment=_containment(scope))

    return _detect(rgb)


def _containment(scope):
    from .inference_scope import DEFAULT_CONTAINMENT
    win = (scope or {}).get("windows") or {}
    try:
        return float(win.get("dedup_contain", DEFAULT_CONTAINMENT))
    except (TypeError, ValueError):
        return DEFAULT_CONTAINMENT


def _scope_iou(detector):
    # 跨窗合并用的 IoU：取本次任务的阈值，界面改过就跟着变。
    return float(getattr(detector, "iou_threshold", DEFAULT_IOU))


def _masked_crop(rgb, region, x1, y1, x2, y2):
    # 裁出 [x1,y1,x2,y2)，返回 (裁剪图, 实际起点 x, 实际起点 y)。
    import numpy as np
    from .onnx_inference import LETTERBOX_FILL

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    cx1, cy1 = max(0, int(x1)), max(0, int(y1))
    cx2, cy2 = min(width, int(x2)), min(height, int(y2))
    crop = np.array(rgb[cy1:cy2, cx1:cx2], copy=True)
    if not region.points or crop.size == 0:
        return crop, cx1, cy1

    points = [(float(p[0]), float(p[1])) for p in region.points]
    rows, cols = crop.shape[0], crop.shape[1]
    ys = np.arange(cy1, cy1 + rows, dtype=np.float64)[:, None]
    xs = np.arange(cx1, cx1 + cols, dtype=np.float64)[None, :]

    inside = np.zeros((rows, cols), dtype=bool)
    j = len(points) - 1
    for i, (xi, yi) in enumerate(points):
        xj, yj = points[j]
        if yi != yj:
            lower, upper = (xi, yi), (xj, yj)
            if yi > yj:
                lower, upper = upper, lower
            crossing = (xs < (upper[0] - lower[0]) * (ys - lower[1])
                        / (upper[1] - lower[1]) + lower[0])
            inside ^= crossing & (ys >= lower[1]) & (ys < upper[1])
        j = i

    # 边上的像素也算在内，与 region_contains_box_center 的边界口径一致
    for i, start in enumerate(points):
        end = points[(i + 1) % len(points)]
        dx, dy = end[0] - start[0], end[1] - start[1]
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq == 0:
            distance = np.hypot(xs - start[0], ys - start[1])
        else:
            t = ((xs - start[0]) * dx + (ys - start[1]) * dy) / seg_len_sq
            np.clip(t, 0.0, 1.0, out=t)
            distance = np.hypot(xs - (start[0] + t * dx), ys - (start[1] + t * dy))
        inside |= distance <= 1e-6

    crop[~inside] = LETTERBOX_FILL
    return crop, cx1, cy1


def run_batch(paths, detector, loader, resize_fn, keys=None,
              progress_fn=None, is_interrupted=None, class_filter=None,
              scope=None, on_result=None):
    # 顺序推理多张图，返回 {key: ImageResult}。
    from .inference_scope import MODE_FULL, check_reference_size, normalize_scope

    results: Dict[int, ImageResult] = {}
    total = len(paths)
    keys = list(keys) if keys is not None else list(range(total))
    scoped = scope is not None and scope.get("mode", MODE_FULL) != MODE_FULL
    for position, path in enumerate(paths):
        if is_interrupted and is_interrupted():
            break
        key = keys[position]
        started = time.perf_counter()
        try:
            rgb = loader(path)
            if rgb is None:
                raise InferenceError("无法读取图像")
            height, width = int(rgb.shape[0]), int(rgb.shape[1])
            if scoped:
                # 逐图校验：ROI 是相对参考图量的，尺寸不符只让这张失败
                check_reference_size(scope, (width, height))
                active = normalize_scope(scope, (width, height))
                boxes = detect_in_scope(rgb, detector, resize_fn, active)
            else:
                boxes = detector.detect(rgb, resize_fn)
            kept = filter_by_class(boxes, class_filter)
            results[key] = ImageResult(key, path, kept, None, width, height)
        except Exception as exc:
            kept = []
            results[key] = ImageResult(key, path, [], str(exc))
        if on_result:
            on_result(key, results[key])
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        if progress_fn:
            progress_fn(position + 1, total, os.path.basename(path),
                        len(kept), elapsed_ms)
    return results


def failure_summary(results):
    # 失败帧摘要，供批量结束后的提示使用。
    failed = [r for r in results.values() if r.error]
    if not failed:
        return ""
    first = failed[0]
    return f"{len(failed)} 张失败，例如 {os.path.basename(first.path)}: {first.error}"


def beijing_timestamp(now=None):
    # 北京时间的时刻（`时:分:秒.毫秒`），不含年月日。
    from datetime import datetime, timedelta, timezone
    tz = timezone(timedelta(hours=8))
    moment = now.astimezone(tz) if now is not None else datetime.now(tz)
    return moment.strftime("%H:%M:%S.%f")[:-3]


def read_sidecar_boxes(image_path):
    import json
    from labelforge.engine.shape_io import box_from_labelme_shape

    json_path = f"{os.path.splitext(image_path)[0]}.json"
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        return None
    boxes = []
    for shape in data["shapes"]:
        box = box_from_labelme_shape(shape)
        if box is not None:
            boxes.append(box)
    return boxes


def sidecar_path(image_path):
    return f"{os.path.splitext(image_path)[0]}.json"


def remove_empty_sidecar(image_path):
    import json

    json_path = sidecar_path(image_path)
    if not os.path.exists(json_path):
        return False
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    shapes = data.get("shapes")
    if not isinstance(shapes, list) or shapes:
        return False
    try:
        os.remove(json_path)
    except OSError:
        return False
    from labelforge.core import json_trace
    json_trace.trace_delete('inference_task.remove_empty_sidecar', json_path,
                            survived=os.path.exists(json_path))
    return True


def write_sidecar_boxes(image_path, boxes, image_width=0, image_height=0):
    # 把检测框写回 sidecar，保留 version/flags/imageData 等其它字段。
    import json
    from labelforge.core.config import LABELME_VERSION
    from labelforge.engine.shape_io import labelme_shape_from_box

    json_path = sidecar_path(image_path)
    data = None
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = None
    if data is None:
        data = {
            "version": LABELME_VERSION,
            "flags": {},
            "imageData": None,
            "imagePath": os.path.basename(image_path),
            "imageHeight": int(image_height),
            "imageWidth": int(image_width),
        }
    data["shapes"] = [labelme_shape_from_box(box) for box in (boxes or [])]
    if image_width:
        data["imageWidth"] = int(image_width)
    if image_height:
        data["imageHeight"] = int(image_height)

    from labelforge.core import json_trace
    json_trace.trace('write_sidecar_boxes 即将覆盖', json_path,
                     new_shapes=len(data["shapes"]))

    tmp_path = f"{json_path}.tmp"
    try:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, json_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return False
    return True


def write_one_result(result, existing=None, replace_auto=False,
                     class_filter=None):
    if result.error:
        return False
    if existing is None:
        existing = read_sidecar_boxes(result.path)
        if existing is None:
            existing = []
    merged = merge_boxes(existing, result.boxes, replace_auto=replace_auto,
                         class_filter=class_filter)
    if merged:
        if not write_sidecar_boxes(result.path, merged, result.width,
                                   result.height):
            raise InferenceError(f"写入失败: {result.path}")
        return True
    # 这时盘上还留着它们，必须先写出真实内容再按需删文件。
    if not existing:
        remove_empty_sidecar(result.path)
        return False
    if not write_sidecar_boxes(result.path, [], result.width, result.height):
        raise InferenceError(f"写入失败: {result.path}")
    remove_empty_sidecar(result.path)
    return False


def write_results(results, memory_boxes=None, replace_auto=False, skip_index=None,
                  class_filter=None):
    # 批量把结果写进各自 sidecar，返回 (写入数, 失败路径列表)。
    memory_boxes = memory_boxes or {}
    written = 0
    failed = []
    for index, result in sorted(results.items()):
        if index == skip_index:
            continue
        try:
            if write_one_result(result, existing=memory_boxes.get(index),
                                replace_auto=replace_auto,
                                class_filter=class_filter):
                written += 1
        except InferenceError:
            failed.append(result.path)
    return written, failed
