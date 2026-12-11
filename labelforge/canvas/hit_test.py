# 检测框命中判定：把鼠标位置（画布坐标）落到具体的框上。

from PySide6.QtCore import QRectF

from ..engine.shape_io import point_in_polygon


def iter_boxes_by_hit_priority(boxes, selected=(), visible=None):
    indexed = [(i, b) for i, b in enumerate(boxes)
               if visible is None or visible(b)]
    points = [(i, b) for i, b in indexed if b.get("shape_type") == "point"]
    rest = [(i, b) for i, b in indexed if b.get("shape_type") != "point"]
    sel = set(selected or ())
    points.sort(key=lambda item: item[0] in sel)
    return list(reversed(points)) + list(reversed(rest))


def canvas_point_of(point, background_rect, scale):
    # 图像坐标 -> 画布坐标，返回 (x, y)。
    return (point[0] * scale + background_rect.left(),
            point[1] * scale + background_rect.top())


def canvas_rect_of_bounds(left, top, width, height, background_rect, scale):
    return QRectF(left * scale + background_rect.left(),
                  top * scale + background_rect.top(),
                  width * scale, height * scale)


def canvas_rect_of(box, background_rect, scale):
    # 框的外接矩形，换算到画布坐标。
    return canvas_rect_of_bounds(box["x"], box["y"],
                                 box["width"], box["height"],
                                 background_rect, scale)


def box_hit_by_cursor(box, cursor, background_rect, scale, point_radius):
    shape_type = box.get("shape_type")
    points = box.get("points")
    if shape_type == "point" and points:
        cx, cy = canvas_point_of(points[0], background_rect, scale)
        return ((cursor.x() - cx) ** 2 + (cursor.y() - cy) ** 2
                <= point_radius ** 2)
    if shape_type in ("polygon", "rotation") and points:
        return point_in_polygon(
            cursor.x(), cursor.y(),
            [canvas_point_of(p, background_rect, scale) for p in points])
    return canvas_rect_of(box, background_rect, scale).contains(cursor)