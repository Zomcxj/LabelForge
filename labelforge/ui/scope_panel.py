# 推理范围面板：全图 / 滑窗 / 区域。
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QRadioButton, QVBoxLayout, QWidget,
)

from ..engine.inference_scope import (
    MODE_FULL, MODE_ROI, MODE_WINDOW,
)
from .dialog_helpers import place_within, sync_titlebar
from .i18n import t as tr
from .theme import ThemeManager
from .widgets.window_params import WindowParamsWidget

_MODE_KEYS = (
    (MODE_FULL, "全图", "整张图推理一次"),
    (MODE_WINDOW, "滑窗", "按窗口切分后逐窗推理，结果合并去重"),
    (MODE_ROI, "区域", "只在画布上画好的区域内推理"),
)


class ScopePanel(QDialog):
    # 范围选择；`selection()` 返回 (mode, windows)。

    # 上的范围提示。非模态后不再有 `exec_()` 的返回值可看，改由信号通知。
    finished_ok = Signal(bool)
    # 网格与区域轮廓。网格不再有面板内的小预览图，只能靠这条信号驱动。
    overlay_changed = Signal()
    # 面板不直接改 `region_boxes`——它拿到的只是一份用于显示的拷贝，
    # 自己删改会和画布上的真身脱节。
    region_delete_requested = Signal(int)
    # 面板自己不画——绘制要拿画布坐标、还要临时框预览，只有画布能做。
    add_region_requested = Signal()
    region_lock_toggled = Signal(int, bool)

    def __init__(self, windows=None, mode=MODE_FULL, region_count=0,
                 reference_size=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("推理范围"))
        self.setMinimumWidth(440)
        self._windows = dict(windows or {})
        self._region_count = int(region_count or 0)
        self._regions = []
        self._reference = reference_size
        self._anchor_rect = None
        self._build_ui()
        self._apply_style()
        self.set_mode(mode)
        # 非模态：`exec_()` 的应用级模态会拦截发往画布的鼠标事件，使
        self.setModal(False)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # 三段（全图/滑窗/区域）都在同一个窗口里，不拆弹窗；但各自有自己
        # 的分组框，选中的那段可编辑、其余置灰。用置灰而不是隐藏，
        # 由此可直接看到另外两种模式当前的参数与区域，无需来回切换核对。
        #
        # 整段禁用会连带禁用标题行里的单选按钮，导致无法切换模式，
        # 所以按钮必须始终保持可用。
        self._buttons = {}
        self.sections = {}
        self._section_bodies = {}
        self._hints = {}

        for mode, name, hint in _MODE_KEYS:
            section = QGroupBox(tr(name))
            section.setObjectName("scopeSection")
            section_layout = QVBoxLayout(section)
            section_layout.setSpacing(6)

            row = QHBoxLayout()
            button = QRadioButton(tr(name))
            button.setObjectName("scopeMode")
            button.toggled.connect(self._on_mode_toggled)
            self._buttons[mode] = button
            row.addWidget(button)
            label = QLabel(tr(hint))
            label.setObjectName("scopeHint")
            self._hints[mode] = label
            row.addWidget(label)
            row.addStretch()
            section_layout.addLayout(row)

            body = QWidget()
            body.setObjectName("scopeSectionBody")
            body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(0, 0, 0, 0)
            body_layout.setSpacing(6)
            section_layout.addWidget(body)
            self._section_bodies[mode] = body

            self.sections[mode] = section
            layout.addWidget(section)

        self.window_params = WindowParamsWidget(
            reference_size=self._reference, spec=self._windows)
        self._section_bodies[MODE_WINDOW].layout().addWidget(self.window_params)

        # 自动进入的会话会独占左键，标签框将无法点选。
        # 其余时间画布与平时完全一样。
        row = QHBoxLayout()
        self.add_region_btn = QPushButton(tr("添加区域"))
        self.add_region_btn.setObjectName("scopeAddRegion")
        self.add_region_btn.setToolTip(tr("在图上拖动即可添加区域"))
        self.add_region_btn.clicked.connect(self.add_region_requested.emit)
        row.addWidget(self.add_region_btn)
        self.region_label = QLabel("")
        self.region_label.setObjectName("scopeHint")
        row.addWidget(self.region_label)
        row.addStretch()
        self._section_bodies[MODE_ROI].layout().addLayout(row)

        # 已画区域的明细：每条显示坐标 + 尺寸，右侧带删除按钮。
        # 只显示计数无法判断位置，也无法删除。
        self.region_list = QListWidget()
        self.region_list.setObjectName("scopeRegionList")
        self.region_list.setMaximumHeight(110)
        self.region_list.setSelectionMode(QListWidget.NoSelection)
        self.region_list.setFocusPolicy(Qt.NoFocus)
        self._section_bodies[MODE_ROI].layout().addWidget(self.region_list)

        self.warn_label = QLabel("")
        self.warn_label.setObjectName("scopeWarn")
        self.warn_label.setWordWrap(True)
        layout.addWidget(self.warn_label)

        # 关窗只剩右上角 X，且关窗不回滚——所有改动都已在 `_refresh`

        self.window_params.changed.connect(self._refresh)

    def done(self, result):
        # 关闭面板（只剩右上角 X 这条路径）时收尾并发信号。
        super().done(result)
        self.finished_ok.emit(result == QDialog.Accepted)

    def _apply_style(self):
        theme = ThemeManager.get_theme()
        self.setStyleSheet(f"""
            {ThemeManager.get_dialog_style()}
            {ThemeManager.get_label_style()}
            QLabel#scopeHint {{ color: {theme['text_secondary']}; }}
            QLabel#scopeWarn {{ color: {theme['accent']}; }}
            /* 三段分组框：一眼分得清全图/滑窗/区域各自的内容。置灰时
               Qt 会自动把标题和内容一起变淡，不需要额外的禁用配色。 */
            QGroupBox#scopeSection {{
                border: 1px solid {theme['border_color']}; border-radius: 4px;
                margin-top: 8px; padding: 8px 6px 6px 6px;
                color: {theme['text_primary']};
            }}
            QGroupBox#scopeSection::title {{
                subcontrol-origin: margin; left: 8px; padding: 0 3px;
                color: {theme['text_secondary']};
            }}
            QRadioButton {{ color: {theme['text_primary']}; padding: 2px; }}
            QPushButton {{
                background-color: {theme['panel_bg']}; color: {theme['text_primary']};
                border: 1px solid {theme['border_color']}; border-radius: 4px;
                padding: 4px 10px;
            }}
            QPushButton:hover {{ border-color: {theme['accent']}; }}
            QListWidget#scopeRegionList {{
                background-color: {theme['panel_bg']};
                color: {theme['text_primary']};
                border: 1px solid {theme['border_color']};
                border-radius: 4px;
            }}
            QLabel#scopeRegionText {{ color: {theme['text_primary']}; }}
            /* 每条区域右侧的锁定与删除按钮：尺寸略小，避免抢占视觉焦点 */
            QPushButton#scopeRegionDelete, QPushButton#scopeRegionLock {{
                padding: 1px 8px; font-size: 11px;
            }}
            QPushButton#scopeAddRegion {{
                padding: 2px 10px;
            }}
        """)

    def refresh_theme(self):
        self._apply_style()
        sync_titlebar(self)

    def showEvent(self, event):
        super().showEvent(event)
        place_within(self, self._anchor_rect, align="top-left")
        sync_titlebar(self)

    # ---------- 对外接口 ----------

    def mode(self):
        for mode, button in self._buttons.items():
            if button.isChecked():
                return mode
        return MODE_FULL

    def _on_mode_toggled(self, checked=False):
        source = self.sender()
        if checked and source is not None:
            self._keep_only(source)
            return
        # 没有 source（直接调用、测试中模拟）或按钮被取消选中：按字典序回退
        if not checked and source is None:
            self._keep_only(self._buttons.get(self._selected_mode())
                            or self._buttons[MODE_FULL])
            return
        self._keep_only(self._buttons[MODE_FULL])

    def _selected_mode(self):
        # 当前选中的模式（按字典序取第一个选中项）。
        for mode, button in self._buttons.items():
            if button.isChecked():
                return mode
        return None

    def _keep_only(self, button):
        # 只让 `button` 保持选中，其余一律取消。
        for other in self._buttons.values():
            if other is button or not other.isChecked():
                continue
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        if not button.isChecked():
            button.setChecked(True)
        self._refresh()

    def set_mode(self, mode):
        button = self._buttons.get(mode) or self._buttons[MODE_FULL]
        for other in self._buttons.values():
            if other is not button and other.isChecked():
                other.blockSignals(True)
                other.setChecked(False)
                other.blockSignals(False)
        button.setChecked(True)
        self._refresh()

    def windows(self):
        return dict(self._windows) if self._windows else {}

    def set_windows(self, windows):
        self._windows = dict(windows or {})
        self.window_params.set_spec(self._windows)
        self._refresh()

    def set_region_count(self, count):
        self._region_count = int(count or 0)
        self._refresh()

    def regions(self):
        return list(getattr(self, '_regions', []))

    def set_regions(self, regions):
        # 填充区域明细列表（坐标 + 删除按钮）。
        self._regions = list(regions or [])
        self._region_count = len(self._regions)
        self._rebuild_region_list()
        self._refresh()

    def _rebuild_region_list(self):
        # 行控件是 `setItemWidget` 挂上去的，`clear()` 不会回收它：不显式
        # 回收的话旧行会一直挂在面板上（切换语言重建几次即不断累积，而且它们
        # 仍能被 findChildren 找到、文本停在上一种语言）。所以先把旧行移除。
        for index in range(self.region_list.count()):
            old = self.region_list.itemWidget(self.region_list.item(index))
            if old is not None:
                old.setParent(None)
                old.deleteLater()
        self.region_list.clear()
        for index, region in enumerate(getattr(self, '_regions', [])):
            item = QListWidgetItem()
            self.region_list.addItem(item)
            widget = self._build_region_row(index, region)
            item.setSizeHint(widget.sizeHint())
            self.region_list.setItemWidget(item, widget)

    def _build_region_row(self, index, region):
        # 单条区域：`#N (x, y) 宽×高` + 锁按钮 + 删除按钮。
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(2, 1, 2, 1)
        line.setSpacing(6)

        locked = bool(region.get('locked', False))
        text = QLabel(f"#{index + 1}  {_region_text(region)}")
        text.setObjectName("scopeRegionText")
        line.addWidget(text)
        line.addStretch()

        lock_btn = QPushButton(tr("解锁") if locked else tr("锁定"))
        lock_btn.setObjectName("scopeRegionLock")
        lock_btn.setToolTip(tr("解锁这个区域（放回检测框上层，可以修改）") if locked
                            else tr("锁定这个区域（放到检测框下层，不能修改）"))
        # 用默认参数绑住 index：闭包直接引用循环变量的话，所有按钮都会改最后一条。
        lock_btn.clicked.connect(
            lambda _checked=False, i=index, want=not locked:
            self.region_lock_toggled.emit(i, want))
        line.addWidget(lock_btn)

        delete_btn = QPushButton(tr("删除"))
        delete_btn.setObjectName("scopeRegionDelete")
        delete_btn.setToolTip(tr("删除这个区域"))
        # 用默认参数绑住 index：闭包直接引用循环变量的话，所有按钮都会删最后一条。
        delete_btn.clicked.connect(
            lambda _checked=False, i=index: self.region_delete_requested.emit(i))
        line.addWidget(delete_btn)
        return row

    def set_reference(self, size):
        # 参考图尺寸：窗口数预估要用它；没有参考图时预估显示为不可用。
        self._reference = size
        self.window_params.set_reference(size)

    def window_params_widget(self):
        # 内嵌的滑窗参数控件（测试与调用方取用）。
        return self.window_params

    def set_anchor_rect(self, rect):
        self._anchor_rect = rect

    def window_spec(self):
        return dict(self.window_params.spec())

    def selection(self):
        # (mode, windows)；窗口参数只在滑窗模式返回。
        mode = self.mode()
        if mode == MODE_WINDOW:
            return mode, dict(self.window_params.spec())
        return mode, None

    def window_summary(self):
        spec = self.window_params.spec()
        if not spec:
            return ""
        ox = spec.get('overlap_x', spec.get('overlap'))
        oy = spec.get('overlap_y', spec.get('overlap'))
        overlap = ox if ox == oy else f"{ox}×{oy}"
        counts = (f" {spec['rows']}×{spec['cols']}"
                  if 'rows' in spec and 'cols' in spec else '')
        return f"{spec.get('w')}×{spec.get('h')} {tr('重叠')} {overlap}{counts}"

    # ---------- 内部 ----------

    def _refresh(self, _checked=None):
        mode = self.mode()
        needs_window = mode == MODE_WINDOW
        needs_region = mode == MODE_ROI
        # 三段始终可见、各自显示自己的内容，只有选中那段可编辑、其余置灰——
        # 置灰既能查看当前值又无法修改。
        for _mode, body in self._section_bodies.items():
            body.setEnabled(_mode == mode)
        # 组框的 `setEnabled(False)` 会连带禁用里面的输入框，所以滑窗参数
        # 不必再单独 `set_editable`：未选中滑窗时那段的内容体就是灰的。
        self.window_params.set_editable(needs_window)
        self.region_label.setText(f"{self._region_count} {tr('个区域')}")

        warnings = []
        if needs_region and not self._region_count:
            warnings.append(tr("没有可用区域，请先画好区域"))
        if needs_window and not self.window_params.is_valid():
            warnings.append(tr("窗口参数非法，请调整"))
        if needs_region:
            warnings.append(tr("区域推理只保留框中心落在区域内的结果"))
        self.warn_label.setText("\n".join(warnings))

        # 所以它必须在每次状态变化后都发出去，不能只在参数变化时发。
        self.overlay_changed.emit()

    def retranslate(self):
        # 切语言后刷新面板文字。
        self.setWindowTitle(tr("推理范围"))
        for mode, name, hint in _MODE_KEYS:
            self._buttons[mode].setText(tr(name))
            self._hints[mode].setText(tr(hint))
            self.sections[mode].setTitle(tr(name))
        self.window_params.retranslate()
        self.add_region_btn.setText(tr("添加区域"))
        self.add_region_btn.setToolTip(tr("在图上拖动即可添加区域"))
        self._rebuild_region_list()
        self._refresh()


def _region_text(region):
    # 区域的一行文字：`(x, y) 宽×高`（外接矩形，多边形也适用）。
    from ..engine.inference_scope import region_bbox

    try:
        x1, y1, x2, y2 = region_bbox(region)
    except Exception:
        return tr("(未知)")
    return (f"({int(round(x1))}, {int(round(y1))}) "
            f"{int(round(x2 - x1))}×{int(round(y2 - y1))}")
