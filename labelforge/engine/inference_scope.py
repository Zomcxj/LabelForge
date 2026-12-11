# 滑窗 / 区域推理的范围枚举、ROI 过滤与结果合并（纯逻辑，无 Qt 与 cv2）。
import copy
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .augmenter.crop import (MAX_WINDOW, ceil_size_for_count,
                              normalized_window, window_starts)
from .onnx_inference import DEFAULT_IOU, nms_per_class
from .onnx_tasks import nms_rotated

MODE_FULL = "full"
MODE_WINDOW = "window"
MODE_ROI = "roi"
MODES = (MODE_FULL, MODE_WINDOW, MODE_ROI)

_SCOPE_KEYS = {"mode", "windows", "regions", "reference_size"}
_WINDOW_KEYS = {"w", "h", "overlap", "overlap_x", "overlap_y",
                "rows", "cols", "dedup_contain"}
# `min_visible` 属裁剪侧的参数（最低可见比例），推理不使用；读配置时放行，
_LEGACY_WINDOW_KEYS = {"min_visible"}
_EDGE_EPS = 1e-6            # 顶点/边命中容差（原图像素坐标）
# 窗口数上限。重叠逼近窗口尺寸时步长退化为 1，窗口数变成图面积量级：
# 20000² 配 640 窗口会排出 3.7 亿个窗口，列表没建完就把内存吃光。
MAX_WINDOWS = 20000


class ScopeError(RuntimeError):
    # 范围配置、ROI 数据或合并参数非法。
    pass


@dataclass
class Region:
    # 一个 ROI：外接矩形（图内）与可选多边形顶点（原图坐标）。
    bbox: Tuple[float, float, float, float]      # (x1, y1, x2, y2)
    points: Optional[List[List[float]]] = None   # 多边形顶点；矩形为 None


def _finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ScopeError(f"{name} 不是有效数字：{value!r}")
    if not math.isfinite(number):
        raise ScopeError(f"{name} 必须是有限数字：{value!r}")
    return number


def iter_windows(iw, ih, spec):
    # 枚举滑窗：返回 [(x, y, w, h), ...]，末窗贴边、不越界。
    return [t[:4] for t in iter_windows_with_index(iw, ih, spec)]


def iter_windows_with_index(iw, ih, spec):
    # 同 `iter_windows()`，但每项多带 `(r, c)` 行列号：`(x, y, w, h, r, c)`。
    try:
        iw, ih = int(iw), int(ih)
    except (TypeError, ValueError):
        raise ScopeError(f"图像尺寸不是整数：{iw!r} x {ih!r}")
    if iw <= 0 or ih <= 0:
        raise ScopeError(f"图像尺寸必须为正：{iw} x {ih}")

    if not isinstance(spec, dict):
        raise ScopeError("窗口参数必须是字典")
    unknown = set(spec) - _WINDOW_KEYS - _LEGACY_WINDOW_KEYS - {"fill"}
    if unknown:
        raise ScopeError(f"窗口参数含未知字段：{sorted(unknown)}")
    if ("rows" not in spec and "cols" not in spec
            and ("w" not in spec or "h" not in spec)):
        raise ScopeError("窗口参数必须包含 w 与 h")

    legacy_overlap = spec.get("overlap", 0)
    try:
        overlap_x = int(spec.get("overlap_x", legacy_overlap))
        overlap_y = int(spec.get("overlap_y", legacy_overlap))
    except (TypeError, ValueError):
        raise ScopeError("横向和纵向重叠必须是整数")
    rows = spec.get("rows")
    cols = spec.get("cols")
    if rows is not None or cols is not None:
        try:
            rows, cols = int(rows), int(cols)
        except (TypeError, ValueError):
            raise ScopeError("行数和列数必须是整数")
        if rows <= 0 or cols <= 0:
            raise ScopeError("行数和列数必须为正")
        raw_w = ceil_size_for_count(iw, cols, overlap_x)
        raw_h = ceil_size_for_count(ih, rows, overlap_y)
    else:
        try:
            raw_w, raw_h = int(spec["w"]), int(spec["h"])
        except (TypeError, ValueError):
            raise ScopeError(f"窗口尺寸必须是整数：{spec.get('w')!r} x {spec.get('h')!r}")
    if raw_w <= 0 or raw_h <= 0:
        raise ScopeError(f"窗口尺寸必须为正：{raw_w} x {raw_h}")
    if raw_w > MAX_WINDOW or raw_h > MAX_WINDOW:
        raise ScopeError(f"窗口尺寸超过上限 {MAX_WINDOW}：{raw_w} x {raw_h}")

    if overlap_x < 0 or overlap_y < 0:
        raise ScopeError("重叠不能为负")

    cw = min(raw_w, iw)
    ch = min(raw_h, ih)
    ox = max(0, min(overlap_x, cw - 1))
    oy = max(0, min(overlap_y, ch - 1))
    xs = window_starts(iw, cw, ox)
    ys = window_starts(ih, ch, oy)
    if rows is not None and len(ys) != rows:
        raise ScopeError(f"行数 {rows} 在当前图像尺寸下不可达，实际为 {len(ys)}")
    if cols is not None and len(xs) != cols:
        raise ScopeError(f"列数 {cols} 在当前图像尺寸下不可达，实际为 {len(xs)}")
    # 先乘后比，不建列表：该检查的意义就在于不要把它建出来
    if len(xs) * len(ys) > MAX_WINDOWS:
        raise ScopeError(
            f"窗口数 {len(xs)} × {len(ys)} = {len(xs) * len(ys)} 超过上限 "
            f"{MAX_WINDOWS}，请加大窗口或减小重叠")
    return [(x, y, cw, ch, r, c)
            for r, y in enumerate(ys, 1)
            for c, x in enumerate(xs, 1)]


def region_bbox(region):
    # ROI 的外接矩形 (x1, y1, x2, y2)；退化或非有限坐标报错。
    if not isinstance(region, dict):
        raise ScopeError(f"ROI 必须是字典：{region!r}")
    shape_type = region.get("shape_type") or "rectangle"

    if shape_type == "polygon" or region.get("points"):
        points = region.get("points") or []
        if len(points) < 3:
            raise ScopeError(f"多边形 ROI 顶点不足：{len(points)}")
        xs, ys = [], []
        for point in points:
            try:
                px, py = point[0], point[1]
            except (TypeError, IndexError):
                raise ScopeError(f"多边形顶点格式不对：{point!r}")
            xs.append(_finite(px, "ROI 顶点 x"))
            ys.append(_finite(py, "ROI 顶点 y"))
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    else:
        x = _finite(region.get("x", 0), "ROI x")
        y = _finite(region.get("y", 0), "ROI y")
        width = _finite(region.get("width", 0), "ROI 宽")
        height = _finite(region.get("height", 0), "ROI 高")
        x1, y1, x2, y2 = x, y, x + width, y + height

    if x2 - x1 <= 0 or y2 - y1 <= 0:
        raise ScopeError(f"ROI 面积必须为正：{(x1, y1, x2, y2)}")
    return (x1, y1, x2, y2)


def iter_regions(regions, image_size):
    # 校验 ROI 列表并裁剪到图内；返回 [Region]。
    if not isinstance(regions, (list, tuple)) or not regions:
        raise ScopeError("选择了区域范围，但没有可用的 ROI")
    try:
        iw, ih = int(image_size[0]), int(image_size[1])
    except (TypeError, ValueError, IndexError):
        raise ScopeError(f"图像尺寸无效：{image_size!r}")
    if iw <= 0 or ih <= 0:
        raise ScopeError(f"图像尺寸必须为正：{iw} x {ih}")

    out = []
    for region in regions:
        x1, y1, x2, y2 = region_bbox(region)
        # 裁到图内；交集为空说明该 ROI 与这张图无关
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(iw), x2), min(float(ih), y2)
        if cx2 - cx1 <= 0 or cy2 - cy1 <= 0:
            raise ScopeError(
                f"ROI 与图像没有有效交集：ROI {(x1, y1, x2, y2)}，图像 {iw}x{ih}")
        points = None
        if region.get("shape_type") == "polygon" or region.get("points"):
            points = [[_finite(p[0], "ROI 顶点 x"), _finite(p[1], "ROI 顶点 y")]
                      for p in region["points"]]
        out.append(Region(bbox=(cx1, cy1, cx2, cy2), points=points))
    return out


def region_contains_box_center(region, box):
    if region is None or not isinstance(box, dict):
        return False
    try:
        cx = float(box.get("x", 0)) + float(box.get("width", 0)) / 2.0
        cy = float(box.get("y", 0)) + float(box.get("height", 0)) / 2.0
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return False

    x1, y1, x2, y2 = region.bbox
    if not (x1 <= cx <= x2 and y1 <= cy <= y2):
        return False
    if not region.points:
        return True

    from .shape_io import point_in_polygon, point_line_distance
    points = region.points
    if point_in_polygon(cx, cy, points):
        return True
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        if point_line_distance((cx, cy), (start, end)) <= _EDGE_EPS:
            return True
    return False


def normalize_scope(scope, image_size):
    # 校验并归一化范围配置；None 表示全图（保持既有行为）。
    if scope is None:
        return None
    if not isinstance(scope, dict):
        raise ScopeError(f"范围配置必须是字典：{scope!r}")

    unknown = set(scope) - _SCOPE_KEYS
    if unknown:
        raise ScopeError(f"范围配置含未知字段：{sorted(unknown)}")

    mode = scope.get("mode", MODE_FULL)
    if mode not in MODES:
        raise ScopeError(f"未知范围模式：{mode!r}")
    if mode == MODE_FULL:
        return {"mode": MODE_FULL}

    out = {"mode": mode}
    if mode == MODE_WINDOW:
        windows = scope.get("windows")
        if not isinstance(windows, dict):
            raise ScopeError("滑窗范围必须提供窗口参数")
        # 立刻用真实图尺寸校验一次，非法参数在启动时就报错
        iter_windows(image_size[0], image_size[1], windows)
        spec = dict(windows)
        for legacy in _LEGACY_WINDOW_KEYS:
            spec.pop(legacy, None)
        out["windows"] = spec
    if mode == MODE_ROI:
        regions = scope.get("regions")
        if not isinstance(regions, (list, tuple)) or not regions:
            raise ScopeError("区域范围必须提供 ROI")
        iter_regions(copy.deepcopy(regions), image_size)
        out["regions"] = copy.deepcopy(regions)

    reference = scope.get("reference_size")
    if reference is not None:
        try:
            rw, rh = int(reference[0]), int(reference[1])
        except (TypeError, ValueError, IndexError):
            raise ScopeError(f"参考图尺寸无效：{reference!r}")
        if rw <= 0 or rh <= 0:
            raise ScopeError(f"参考图尺寸必须为正：{rw} x {rh}")
        out["reference_size"] = (rw, rh)
    return out


def check_reference_size(scope, image_size):
    if scope is None or "reference_size" not in scope:
        return
    reference = scope["reference_size"]
    try:
        iw, ih = int(image_size[0]), int(image_size[1])
    except (TypeError, ValueError, IndexError):
        raise ScopeError(f"图像尺寸无效：{image_size!r}")
    if (iw, ih) != tuple(reference):
        raise ScopeError(
            f"图像尺寸 {iw}x{ih} 与参考图 {reference[0]}x{reference[1]} 不一致，"
            "区域坐标无法对应")


# 跨窗拼合同一目标时的判定阈值：横向几乎重合、竖向首尾相接、合并后不暴涨
PARTIAL_X_OVERLAP = 0.8
PARTIAL_SIZE_RATIO = 1.67
PARTIAL_GAP_RATIO = 0.35
PARTIAL_UNION_GROWTH = 2.2

# 小框被另一个框覆盖的比例达到这个值，就认定是重复检出
DEFAULT_CONTAINMENT = 0.85
CROSS_LABEL_AREA_RATIO = 0.25


def _rect_area(x1, y1, x2, y2):
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _containment_ratio(first, second):
    # 小框被另一个框覆盖的比例（交叠 / 小框面积）；同形状才算。
    shape_a = first.get("shape_type") or "rectangle"
    shape_b = second.get("shape_type") or "rectangle"
    if shape_a != shape_b:
        return 0.0
    # 旋转框/多边形按外接框算包含关系会误删，交给各自的 NMS
    if shape_a != "rectangle":
        return 0.0
    ax1, ay1, ax2, ay2 = _as_rect(first)
    bx1, by1, bx2, by2 = _as_rect(second)
    area_a = _rect_area(ax1, ay1, ax2, ay2)
    area_b = _rect_area(bx1, by1, bx2, by2)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    if first.get("label") != second.get("label"):
        if min(area_a, area_b) / max(area_a, area_b) < CROSS_LABEL_AREA_RATIO:
            return 0.0
    inter = _rect_area(max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2))
    return inter / min(area_a, area_b)


def _drop_contained(boxes, threshold):
    # 小框被另一个框覆盖的比例 ≥ 阈值时删掉小的（不分类别）。
    if threshold <= 0:
        return boxes
    alive = sorted(boxes, key=lambda b: float(b.get("score") or 0.0),
                   reverse=True)
    index = 0
    while index < len(alive):
        other = index + 1
        removed = False
        while other < len(alive):
            if _containment_ratio(alive[index], alive[other]) >= threshold:
                first_area = _rect_area(*_as_rect(alive[index]))
                other_area = _rect_area(*_as_rect(alive[other]))
                if first_area < other_area:
                    alive.pop(index)
                    removed = True
                    break
                alive.pop(other)
                continue
            other += 1
        if not removed:
            index += 1
    return alive


def _as_rect(box):
    x = float(box.get("x", 0.0))
    y = float(box.get("y", 0.0))
    return x, y, x + float(box.get("width", 0.0)), y + float(box.get("height", 0.0))


def _is_split_pair(first, second):
    # 两个框是不是同一目标被窗口边界切成的上下两段。
    if first.get("label") != second.get("label"):
        return False
    for box in (first, second):
        if box.get("shape_type") not in (None, "rectangle", ""):
            return False
    if first.get("_chunk") == second.get("_chunk"):
        return False

    ax1, ay1, ax2, ay2 = _as_rect(first)
    bx1, by1, bx2, by2 = _as_rect(second)
    a_w, a_h = ax2 - ax1, ay2 - ay1
    b_w, b_h = bx2 - bx1, by2 - by1
    if min(a_w, a_h, b_w, b_h) <= 0:
        return False

    overlap_x = min(ax2, bx2) - max(ax1, bx1)
    if overlap_x / min(a_w, b_w) < PARTIAL_X_OVERLAP:
        return False

    ratio = a_w / b_w
    if not (1.0 / PARTIAL_SIZE_RATIO <= ratio <= PARTIAL_SIZE_RATIO):
        return False

    # 不能在这里拼成一个大框
    overlap_y = min(ay2, by2) - max(ay1, by1)
    if overlap_y / min(a_h, b_h) > 0.5:
        return False

    gap = max(ay1, by1) - min(ay2, by2)
    if gap > PARTIAL_GAP_RATIO * max(a_h, b_h):
        return False

    union_h = max(ay2, by2) - min(ay1, by1)
    return union_h <= PARTIAL_UNION_GROWTH * max(a_h, b_h)


def _merge_split_pairs(boxes):
    # 把被切开的两段并成整框；分数取较高者，其余字段沿用高分那份。
    ordered = sorted(boxes, key=lambda b: float(b.get("score", 0.0)),
                     reverse=True)
    alive = [True] * len(ordered)
    for index, first in enumerate(ordered):
        if not alive[index]:
            continue
        for other in range(index + 1, len(ordered)):
            if not alive[other]:
                continue
            if not _is_split_pair(first, ordered[other]):
                continue
            ax1, ay1, ax2, ay2 = _as_rect(first)
            bx1, by1, bx2, by2 = _as_rect(ordered[other])
            merged = dict(first)
            merged["x"] = min(ax1, bx1)
            merged["y"] = min(ay1, by1)
            merged["width"] = max(ax2, bx2) - merged["x"]
            merged["height"] = max(ay2, by2) - merged["y"]
            ordered[index] = merged
            first = merged
            alive[other] = False
    return [box for box, keep in zip(ordered, alive) if keep]


def merge_scope_results(chunks, iou_threshold=DEFAULT_IOU, image_size=None,
                        containment=DEFAULT_CONTAINMENT):
    # 把各窗口/各 ROI 的结果合并到原图坐标，按类别 NMS 去重。
    merged = []
    for chunk_index, chunk in enumerate(chunks or []):
        if not chunk or len(chunk) != 3:
            continue
        offset_x, offset_y, boxes = chunk
        try:
            dx, dy = float(offset_x), float(offset_y)
        except (TypeError, ValueError):
            continue
        for box in boxes or []:
            if not isinstance(box, dict):
                continue
            try:
                x = float(box.get("x", 0)) + dx
                y = float(box.get("y", 0)) + dy
                width = float(box.get("width", 0))
                height = float(box.get("height", 0))
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x, y, width, height)):
                continue
            if width <= 0 or height <= 0:
                continue
            if image_size is not None:
                iw, ih = float(image_size[0]), float(image_size[1])
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(iw, x + width), min(ih, y + height)
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    continue
                x, y, width, height = x1, y1, x2 - x1, y2 - y1
            item = dict(box)
            # 记住来自哪个窗口：只有跨窗的两段才允许拼合
            item["_chunk"] = chunk_index
            item["x"], item["y"] = x, y
            item["width"], item["height"] = width, height
            if box.get("points"):
                # 多边形 / 旋转框 / 关键点的顶点也要跟着平移：只改 bbox 会让
                # 形状留在窗口坐标里，跨窗合并后整片位移
                shifted = [[float(p[0]) + dx, float(p[1]) + dy]
                           for p in box["points"]]
                if image_size is not None and box.get("shape_type") != "rotation":
                    for point in shifted:
                        point[0] = min(max(0.0, point[0]), iw)
                        point[1] = min(max(0.0, point[1]), ih)
                item["points"] = shifted
            merged.append(item)

    if not merged:
        return []

    import numpy as np
    # 旋转框按真实多边形 IoU 去重；其余形状仍是轴对齐口径
    rotations = [b for b in merged
                 if b.get("shape_type") == "rotation"
                 and len(b.get("points") or []) >= 4]
    rotation_ids = {id(b) for b in rotations}
    others = [b for b in merged if id(b) not in rotation_ids]
    out = []
    if others:
        boxes = np.array([[b["x"], b["y"], b["x"] + b["width"],
                           b["y"] + b["height"]] for b in others],
                         dtype=np.float64)
        scores = np.array([float(b.get("score", 0.0)) for b in others],
                          dtype=np.float64)
        class_ids = np.array([int(b.get("class_id", -1)) for b in others],
                             dtype=np.int64)
        kept = nms_per_class(boxes, scores, class_ids, iou_threshold)
        out.extend(others[i] for i in kept)
    if rotations:
        out.extend(rotations[i] for i in nms_rotated(rotations, iou_threshold))
    out = _drop_contained(out, containment)
    out = _merge_split_pairs(out)
    out.sort(key=lambda b: float(b.get("score", 0.0)), reverse=True)
    for box in out:
        box.pop("_chunk", None)
    return out
