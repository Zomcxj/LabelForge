"""视频弹窗：抽帧与合成两个标签页。

- 抽帧页：选视频 → 探测 → 按「每秒抽几帧」导出图片 + 清单。
- 合成页：选图片目录 → 自动判断有没有 `video_manifest.json`：
  有就按清单的时长合成（不用填帧率），没有才用用户填的「每秒几帧」。

两页各有自己的动作按钮与提示区，`action` 记录用户按的是哪一个，
主窗口据此分发到对应的后台任务。

按「开始」只发 `start_requested`，不关窗：任务在跑时弹窗留着显示底部
进度条（参数锁住），跑完由主窗口 `accept()` 关掉。参数非法不发信号，
在当前页的提示区说明原因。
"""
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QCheckBox, QComboBox, QDialog,
    QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from .dialog_helpers import center_on_parent, sync_titlebar
from .i18n import t as tr
from .theme import ThemeManager

# 后缀只是给选择框用的提示，能不能解码由 cv2 决定：监控常见的 .dav/.ts
# 也要能直接挑到，否则用户得先切「所有文件」。
VIDEO_FILTER = ("视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm *.m4v "
                "*.dav *.ts *.m2ts *.mts *.mpg *.mpeg *.3gp *.vob *.rmvb *.asf);;"
                "所有文件 (*)")

# 拖放接受的视频后缀（与选择框同一份，避免两处各写一遍）
VIDEO_SUFFIXES = (
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".m4v",
    ".dav", ".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".3gp", ".vob",
    ".rmvb", ".asf",
)

# 预览缩略图的最大显示尺寸（宽, 高）；按比例缩到框内，不放大
PREVIEW_BOX = (320, 180)

# 导出尺寸：(显示名, 目标高度)；None = 原尺寸
SIZE_CHOICES = (
    ("原尺寸", None),
    ("480p", 480),
    ("720p", 720),
    ("1080p", 1080),
    ("1440p", 1440),
    ("2160p", 2160),
)

ACTION_EXTRACT = "extract"
ACTION_COMPOSE = "compose"
ACTION_RENDER = "render"

# 正在跑的探测线程。不能只挂在弹窗实例上：连续选两次视频时前一个线程
# 的引用会被覆盖、对象被回收，Qt 随即终止进程（实测 exit 127）。这里
# 统一持有，线程跑完自己摘掉。
_ACTIVE_PROBE_WORKERS = set()


class _OverlayGroup:
    """一组「叠加标签框」控件。

    两个标签页各有一组：合成页的类别来自 sidecar 标注，推理成片页的类别
    来自模型的类别表，数据源不同，不能共用同一个列表控件（两页同时存在，
    各自要显示各自的内容）。
    """

    def __init__(self, overlay_check, label_list, all_btn, none_btn,
                 show_label_check, show_score_check):
        self.overlay_check = overlay_check
        self.label_list = label_list
        self.all_btn = all_btn
        self.none_btn = none_btn
        self.show_label_check = show_label_check
        self.show_score_check = show_score_check

    def widgets(self):
        return (self.label_list, self.all_btn, self.none_btn,
                self.show_label_check, self.show_score_check)

    def set_checked(self, checked):
        state = Qt.Checked if checked else Qt.Unchecked
        for index in range(self.label_list.count()):
            self.label_list.item(index).setCheckState(state)

    def selected(self):
        """勾选的类别名列表（顺序跟列表一致）。"""
        chosen = []
        for index in range(self.label_list.count()):
            item = self.label_list.item(index)
            if item.checkState() == Qt.Checked:
                chosen.append(item.data(Qt.UserRole))
        return chosen

    def fill(self, labels):
        """重建类别列表；有内容时主开关默认打开，因为默认行为是显示框。"""
        self.label_list.clear()
        for label, count in (labels or {}).items():
            text = f"{label} ({count})" if count else str(label)
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.label_list.addItem(item)
        self.overlay_check.setChecked(bool(labels))

    def options(self):
        """当前勾选；没有可选类别或主开关关着时返回 None。"""
        if self.label_list.count() == 0:
            return None
        if not self.overlay_check.isChecked():
            return None
        return {
            "labels": self.selected(),
            "show_labels": self.show_label_check.isChecked(),
            "show_scores": self.show_score_check.isChecked(),
        }


class VideoDialog(QDialog):
    """抽帧 / 合成配置弹窗。

    `action` 是用户最后按下的动作（`extract` 或 `compose`）；
    `settings()` 按当前动作返回对应参数。
    """

    start_requested = Signal(str, dict)
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._video_path = ""
        self._info = None
        self._compose_dir = ""
        self._compose_manifest = None      # 探测到的清单，None = 没有
        self._compose_plan = None
        self._compose_images = []          # 合成要用的图片（扫标注用）
        self._render_class_names = []      # 模型类别表（推理成片页列类别）
        self._render_model_name = ""
        self._running = False              # 任务在跑：锁参数、亮进度条
        self._probe_worker = None          # 后台探测线程（选完视频就探）
        self.action = ACTION_EXTRACT
        self._build_ui()
        self._apply_style()
        self._sync_extract_enabled()
        self._sync_compose_enabled()
        self._sync_render_enabled()

    # ---------- 界面 ----------

    def _build_ui(self):
        self.setWindowTitle(tr("选择视频抽帧或图片合成"))
        self.setMinimumWidth(560)
        # 拖视频进弹窗就能选，不必点按钮翻目录
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_extract_tab(), tr("抽帧"))
        self.tabs.addTab(self._build_compose_tab(), tr("合成"))
        self.tabs.addTab(self._build_render_tab(), tr("推理成片"))
        layout.addWidget(self.tabs)

        # 底部进度条：任务跑起来才显示，空闲时不占视觉
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("videoHint")
        self.progress_label.setVisible(False)
        layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("videoProgress")
        # 与全项目进度条一致：16px 高 + 8px 圆角（原先为 12px 直角，与其他控件不统一）
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

    # ---------- 任务状态 ----------

    def _verb(self):
        if self.action == ACTION_COMPOSE:
            return tr("合成中")
        if self.action == ACTION_RENDER:
            return tr("推理成片中")
        return tr("抽帧中")

    def set_running(self, running):
        """锁/解锁参数与开始按钮；「取消」按钮的含义随之改变。"""
        self._running = bool(running)
        self._sync_extract_enabled()
        self._sync_compose_enabled()
        self._sync_render_enabled()

    def begin_run(self):
        """按下「开始」：先亮不确定态进度条，收到进度再变确定态。"""
        self.set_running(True)
        self.progress_bar.setVisible(True)
        self.progress_label.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.progress_label.setText(self._verb())

    def set_progress(self, done, total):
        """进度回灌：`total` 为 0 时保持不确定态。"""
        self.progress_bar.setVisible(True)
        self.progress_label.setVisible(True)
        if total > 0:
            self.progress_bar.setRange(0, int(total))
            self.progress_bar.setValue(int(done))
            self.progress_label.setText(f"{self._verb()} {int(done)}/{int(total)}")
        else:
            self.progress_bar.setRange(0, 0)
            self.progress_label.setText(self._verb())

    def show_hint(self, message):
        """在当前页的提示区说明原因（不关窗）。"""
        if self.action == ACTION_COMPOSE:
            self.compose_hint_label.setText(message)
        elif self.action == ACTION_RENDER:
            self.render_hint_label.setText(message)
        else:
            self.hint_label.setText(message)

    def _on_cancel_clicked(self):
        """跑任务时「取消」是取消任务（留着看进度），空闲时才是关窗。"""
        if self._running:
            self.progress_label.setText(tr("正在取消..."))
            self.cancel_requested.emit()
            return
        self.reject()

    def reject(self):
        """关窗前先等后台探测收尾。

        探测线程还没回来就关窗，进程带着运行中的 QThread 退出会直接崩
        （实测 exit 127）。探测最多几秒，等它比崩掉好。
        """
        self._wait_for_probe()
        super().reject()

    def accept(self):
        # 任务跑完时主窗口会 accept() 关窗，同样不能留线程在跑
        self._wait_for_probe()
        super().accept()

    def _wait_for_probe(self):
        for worker in list(_ACTIVE_PROBE_WORKERS):
            try:
                if worker.isRunning():
                    worker.wait(5000)
            except RuntimeError:
                # 线程对象已被 Qt 删掉，没有可等的东西
                pass

    def _build_size_cell(self, grid, row, combo_name, hint_name):
        """输出尺寸下拉 + 实时落点提示，返回 (combo, hint_label)。"""
        from ..engine.video_io import scaled_size

        label = QLabel(tr("输出尺寸"))
        grid.addWidget(label, row, 0)

        holder = QHBoxLayout()
        holder.setSpacing(6)
        combo = QComboBox()
        for text, height in SIZE_CHOICES:
            combo.addItem(tr(text), height)
        combo.setCurrentIndex(0)
        holder.addWidget(combo)

        hint = QLabel("")
        hint.setObjectName("videoInfo")
        holder.addWidget(hint)
        holder.addStretch()
        grid.addLayout(holder, row, 1)

        def _refresh(*_args):
            info = getattr(self, "_info", None)
            height = combo.currentData()
            if info is None:
                hint.setText("")
                return
            width, out_height = scaled_size(info.width, info.height, height)
            if height is None:
                hint.setText(f"{tr('原尺寸')} {width}×{out_height}")
            else:
                hint.setText(f"→ {width}×{out_height}")

        combo.currentIndexChanged.connect(_refresh)
        setattr(self, combo_name, combo)
        setattr(self, hint_name, hint)
        setattr(self, combo_name + "_refresh", _refresh)
        return combo, hint

    def _build_extract_tab(self):
        self.extract_tab = QWidget()
        layout = QVBoxLayout(self.extract_tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        source = QHBoxLayout()
        source.setSpacing(6)
        self.pick_btn = QPushButton(tr("选择视频"))
        self.pick_btn.setObjectName("optionsBtn")
        self.pick_btn.setFixedHeight(24)
        self.pick_btn.setToolTip(tr("选择视频文件"))
        self.pick_btn.clicked.connect(self._pick_video)
        source.addWidget(self.pick_btn)

        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText(tr("尚未选择视频"))
        source.addWidget(self.path_edit, 1)
        layout.addLayout(source)

        self.info_label = QLabel("")
        self.info_label.setObjectName("videoInfo")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        # 首帧缩略图：只看文件名容易选错片子
        self.preview_label = QLabel("")
        self.preview_label.setObjectName("videoPreview")
        self.preview_label.setFixedHeight(PREVIEW_BOX[1])
        layout.addWidget(self.preview_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        self.fps_lbl = QLabel(tr("每秒抽几帧"))
        grid.addWidget(self.fps_lbl, 0, 0)
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.01, 1000.0)
        self.fps_spin.setDecimals(3)
        self.fps_spin.setSingleStep(1.0)
        self.fps_spin.setValue(1.0)
        self.fps_spin.setToolTip(tr("超过源帧率时按源帧率上限"))
        grid.addWidget(self.fps_spin, 0, 1)

        self.format_lbl = QLabel(tr("图片格式"))
        grid.addWidget(self.format_lbl, 0, 2)
        self.format_combo = QComboBox()
        self.format_combo.addItems(["jpg", "png"])
        self.format_combo.currentTextChanged.connect(self._on_format_changed)
        grid.addWidget(self.format_combo, 0, 3)

        self.start_lbl = QLabel(tr("起始时间(秒)"))
        grid.addWidget(self.start_lbl, 1, 0)
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, 100000.0)
        self.start_spin.setDecimals(3)
        grid.addWidget(self.start_spin, 1, 1)

        self.end_lbl = QLabel(tr("结束时间(秒)"))
        grid.addWidget(self.end_lbl, 1, 2)
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0.0, 100000.0)
        self.end_spin.setDecimals(3)
        grid.addWidget(self.end_spin, 1, 3)

        # 改帧率/起止时间就要立刻知道会抽出几张，省得跑完才发现数量不对
        for spin in (self.fps_spin, self.start_spin, self.end_spin):
            spin.valueChanged.connect(self._update_extract_count)

        self.quality_lbl = QLabel(tr("jpg 质量"))
        grid.addWidget(self.quality_lbl, 2, 0)
        self.quality_spin = QDoubleSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setDecimals(0)
        self.quality_spin.setValue(95)
        grid.addWidget(self.quality_spin, 2, 1)

        self.out_lbl = QLabel(tr("输出目录"))
        grid.addWidget(self.out_lbl, 3, 0)
        # 只读：输出目录固定在视频同级、自动创建，用户不能另选位置
        self.out_edit = QLineEdit()
        self.out_edit.setReadOnly(True)
        grid.addWidget(self.out_edit, 3, 1, 1, 3)
        self._build_size_cell(grid, 4, "extract_size_combo", "extract_size_hint")

        layout.addLayout(grid)

        # 实际会抽出的张数，放在参数区最下面
        self.extract_count_label = QLabel("")
        self.extract_count_label.setObjectName("videoCount")
        self.extract_count_label.setWordWrap(True)
        layout.addWidget(self.extract_count_label)

        self.hint_label = QLabel("")
        self.hint_label.setObjectName("videoHint")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_btn = QPushButton(tr("取消"))
        self.cancel_btn.setObjectName("optionsBtn")
        self.cancel_btn.setFixedHeight(26)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        buttons.addWidget(self.cancel_btn)

        self.start_btn = QPushButton(tr("开始抽帧"))
        self.start_btn.setObjectName("optionsBtn")
        self.start_btn.setFixedHeight(26)
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self._on_start_extract)
        buttons.addWidget(self.start_btn)
        layout.addLayout(buttons)

        self._on_format_changed(self.format_combo.currentText())
        return self.extract_tab

    def _build_compose_tab(self):
        self.compose_tab = QWidget()
        layout = QVBoxLayout(self.compose_tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        source = QHBoxLayout()
        source.setSpacing(6)
        self.compose_pick_btn = QPushButton(tr("选择图片目录"))
        self.compose_pick_btn.setObjectName("optionsBtn")
        self.compose_pick_btn.setFixedHeight(24)
        self.compose_pick_btn.clicked.connect(self._pick_compose_dir)
        source.addWidget(self.compose_pick_btn)

        self.compose_dir_edit = QLineEdit()
        self.compose_dir_edit.setReadOnly(True)
        self.compose_dir_edit.setPlaceholderText(tr("请先选择图片目录"))
        source.addWidget(self.compose_dir_edit, 1)
        layout.addLayout(source)

        self.compose_info_label = QLabel("")
        self.compose_info_label.setObjectName("videoInfo")
        self.compose_info_label.setWordWrap(True)
        layout.addWidget(self.compose_info_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        self.compose_fps_lbl = QLabel(tr("每秒几帧"))
        grid.addWidget(self.compose_fps_lbl, 0, 0)
        self.compose_fps_spin = QDoubleSpinBox()
        self.compose_fps_spin.setRange(0.01, 1000.0)
        self.compose_fps_spin.setDecimals(3)
        self.compose_fps_spin.setValue(5.0)
        self.compose_fps_spin.setToolTip(tr("无清单时按每秒几帧合成"))
        grid.addWidget(self.compose_fps_spin, 0, 1)

        self.compose_out_lbl = QLabel(tr("输出视频"))
        grid.addWidget(self.compose_out_lbl, 1, 0)
        # 只读：输出路径由来源推导，避免覆盖别人的文件
        self.compose_out_edit = QLineEdit()
        self.compose_out_edit.setReadOnly(True)
        grid.addWidget(self.compose_out_edit, 1, 1)

        # 合成范围：从第几张到第几张（包含两端），默认 0 到最后一张
        self.compose_range_lbl = QLabel(tr("合成范围"))
        grid.addWidget(self.compose_range_lbl, 2, 0)
        range_row = QHBoxLayout()
        range_row.setSpacing(6)
        self.compose_start_spin = QSpinBox()
        self.compose_start_spin.setRange(0, 0)
        self.compose_start_spin.setValue(0)
        self.compose_start_spin.setToolTip(tr("从第几张开始（含这张，从 0 数）"))
        range_row.addWidget(self.compose_start_spin)
        range_row.addWidget(QLabel(tr("到")))
        self.compose_end_spin = QSpinBox()
        self.compose_end_spin.setRange(0, 0)
        self.compose_end_spin.setValue(0)
        self.compose_end_spin.setToolTip(tr("合成到第几张（含这张）"))
        range_row.addWidget(self.compose_end_spin)
        range_row.addStretch()
        grid.addLayout(range_row, 2, 1)
        # 输入完就纠正越界（起始 > 结束这种）
        self.compose_start_spin.valueChanged.connect(self._on_compose_range_changed)
        self.compose_end_spin.valueChanged.connect(self._on_compose_range_changed)

        layout.addLayout(grid)

        layout.addWidget(self._build_overlay_group("compose"))

        self.compose_hint_label = QLabel("")
        self.compose_hint_label.setObjectName("videoHint")
        self.compose_hint_label.setWordWrap(True)
        layout.addWidget(self.compose_hint_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.compose_cancel_btn = QPushButton(tr("取消"))
        self.compose_cancel_btn.setObjectName("optionsBtn")
        self.compose_cancel_btn.setFixedHeight(26)
        self.compose_cancel_btn.clicked.connect(self._on_cancel_clicked)
        buttons.addWidget(self.compose_cancel_btn)

        self.compose_btn = QPushButton(tr("开始合成"))
        self.compose_btn.setObjectName("optionsBtn")
        self.compose_btn.setFixedHeight(26)
        self.compose_btn.clicked.connect(self._on_start_compose)
        buttons.addWidget(self.compose_btn)
        layout.addLayout(buttons)

        return self.compose_tab

    def _build_render_tab(self):
        """逐帧推理成片：源视频 + 模型 + 叠加选项 + 输出。

        与抽帧页共用同一个「已选视频」（同一份源，选一次就能抽帧或成片），
        但输出路径与叠加选项独立。
        """
        self.render_tab = QWidget()
        layout = QVBoxLayout(self.render_tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        source = QHBoxLayout()
        source.setSpacing(6)
        self.render_pick_btn = QPushButton(tr("选择视频"))
        self.render_pick_btn.setObjectName("optionsBtn")
        self.render_pick_btn.setFixedHeight(24)
        self.render_pick_btn.setToolTip(tr("选择视频文件"))
        self.render_pick_btn.clicked.connect(self._pick_video)
        source.addWidget(self.render_pick_btn)

        self.render_path_edit = QLineEdit()
        self.render_path_edit.setReadOnly(True)
        self.render_path_edit.setPlaceholderText(tr("尚未选择视频"))
        source.addWidget(self.render_path_edit, 1)
        layout.addLayout(source)

        self.render_info_label = QLabel("")
        self.render_info_label.setObjectName("videoInfo")
        self.render_info_label.setWordWrap(True)
        layout.addWidget(self.render_info_label)

        self.render_model_label = QLabel("")
        self.render_model_label.setObjectName("videoInfo")
        self.render_model_label.setWordWrap(True)
        layout.addWidget(self.render_model_label)

        # 没加载模型时的显眼提示：只把开始按钮变灰会表现为这页不可用。
        # 用强调色（videoHint）并说清去哪加载，加载完自动隐藏。
        self.render_model_hint_label = QLabel(tr(
            "还没有加载模型：点画布上方参数行里的「加载模型」，"
            "本页才能开始逐帧推理。"))
        self.render_model_hint_label.setObjectName("videoHint")
        self.render_model_hint_label.setWordWrap(True)
        self.render_model_hint_label.setVisible(False)
        layout.addWidget(self.render_model_hint_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        self.render_out_lbl = QLabel(tr("输出视频"))
        grid.addWidget(self.render_out_lbl, 0, 0)
        self.render_out_edit = QLineEdit()
        self.render_out_edit.setReadOnly(True)
        grid.addWidget(self.render_out_edit, 0, 1)
        self._build_size_cell(grid, 1, "render_size_combo", "render_size_hint")
        layout.addLayout(grid)

        layout.addWidget(self._build_overlay_group("render"))

        track_row = QHBoxLayout()
        track_row.setSpacing(6)
        self.track_check = QCheckBox(tr("跨帧跟踪"))
        self.track_check.setChecked(True)
        self.track_check.setToolTip(
            tr("给每个目标分配稳定的轨迹编号，并抑制框的抖动"))
        self.track_check.toggled.connect(self._apply_tracking_enabled)
        track_row.addWidget(self.track_check)

        track_row.addWidget(QLabel(tr("匹配 IoU")))
        self.track_iou_spin = QDoubleSpinBox()
        self.track_iou_spin.setRange(0.05, 0.95)
        self.track_iou_spin.setSingleStep(0.05)
        self.track_iou_spin.setDecimals(2)
        self.track_iou_spin.setValue(0.30)
        # 定宽 70：带步进按钮时编辑区只剩 50 px，正好放下「0.30」；
        # 去掉步进按钮后余量更足，也不受缩放影响
        self.track_iou_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.track_iou_spin.setFixedWidth(70)
        track_row.addWidget(self.track_iou_spin)

        track_row.addWidget(QLabel(tr("短轨迹阈值")))
        self.min_hits_spin = QSpinBox()
        self.min_hits_spin.setRange(1, 30)
        self.min_hits_spin.setValue(2)
        # 定宽 40：40 px 装不下「数字 + 步进按钮」，同样去掉按钮
        self.min_hits_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.min_hits_spin.setFixedWidth(40)
        self.min_hits_spin.setToolTip(tr("命中帧数少于该值的轨迹被丢弃"))
        track_row.addWidget(self.min_hits_spin)

        track_row.addWidget(QLabel(tr("最大丢失")))
        self.max_misses_spin = QSpinBox()
        self.max_misses_spin.setRange(1, 120)
        self.max_misses_spin.setValue(3)
        self.max_misses_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.max_misses_spin.setFixedWidth(40)
        self.max_misses_spin.setToolTip(
            tr("连续多少帧没匹配上就结束这条轨迹"))
        track_row.addWidget(self.max_misses_spin)

        track_row.addWidget(QLabel(tr("平滑")))
        self.smooth_combo = QComboBox()
        self.smooth_combo.addItem(tr("滑动中位数"), "median")
        self.smooth_combo.addItem(tr("指数滑动平均"), "ema")
        self.smooth_combo.addItem(tr("不平滑"), "none")
        track_row.addWidget(self.smooth_combo)
        track_row.addStretch()
        layout.addLayout(track_row)

        dataset_row = QHBoxLayout()
        dataset_row.setSpacing(6)
        self.export_dataset_check = QCheckBox(tr("导出逐帧标注"))
        self.export_dataset_check.setChecked(True)
        self.export_dataset_check.setToolTip(
            tr("每帧存一张图和一个 JSON，可直接作为训练集"))
        self.export_dataset_check.toggled.connect(self._update_dataset_hint)
        dataset_row.addWidget(self.export_dataset_check)
        self.dataset_hint = QLabel("")
        self.dataset_hint.setObjectName("videoHint")
        dataset_row.addWidget(self.dataset_hint)
        dataset_row.addStretch()
        layout.addLayout(dataset_row)

        note = QLabel(tr("逐帧推理：每一帧都推理并画框，速度比抽帧慢；"
                         "框会烧进画面，之后不能再改。"))
        note.setObjectName("videoHint")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.render_hint_label = QLabel("")
        self.render_hint_label.setObjectName("videoHint")
        self.render_hint_label.setWordWrap(True)
        layout.addWidget(self.render_hint_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.render_cancel_btn = QPushButton(tr("取消"))
        self.render_cancel_btn.setObjectName("optionsBtn")
        self.render_cancel_btn.setFixedHeight(26)
        self.render_cancel_btn.clicked.connect(self._on_cancel_clicked)
        buttons.addWidget(self.render_cancel_btn)

        self.render_btn = QPushButton(tr("开始推理成片"))
        self.render_btn.setObjectName("optionsBtn")
        self.render_btn.setFixedHeight(26)
        self.render_btn.clicked.connect(self._on_start_render)
        buttons.addWidget(self.render_btn)
        layout.addLayout(buttons)

        return self.render_tab

    def _apply_tracking_enabled(self, enabled):
        """关闭跟踪时匹配阈值、短轨迹阈值与平滑都没有作用对象，一并置灰。"""
        ready = bool(enabled) and not self._running
        for widget in (self.track_iou_spin, self.min_hits_spin,
                       self.max_misses_spin, self.smooth_combo):
            widget.setEnabled(ready)
        self.smooth_combo.setToolTip(
            "" if enabled else tr("平滑需要跨帧跟踪"))

    def _update_dataset_hint(self, _checked=False):
        """在「导出逐帧标注」旁显示预计占用。"""
        if not self.export_dataset_check.isChecked():
            self.dataset_hint.setText("")
            return
        info = getattr(self, "_info", None)
        if info is None:
            self.dataset_hint.setText(tr("未选择视频"))
            return
        frames = max(1, int(getattr(info, "frame_count", 0) or 0))
        pixels = int(getattr(info, "width", 0)) * int(getattr(info, "height", 0))
        # jpg 约按原始像素的 10% 估、每帧 JSON 约 400 字节
        image_bytes = pixels * 3 * 0.10
        total_mb = frames * (image_bytes + 400) / (1024 * 1024)
        self.dataset_hint.setText(f"{tr('预计占用')} {total_mb:.0f} MB")

    def _build_overlay_group(self, attr):
        """「叠加标签框」一组控件：主开关 + 类别多选 + 类别名/置信度开关。

        默认跟着画布走（显示类别名、显示置信度都开），免得编辑器里看到的
        和导出的视频不一样。

        `attr` 是属性前缀：`compose` 或 `render`，两组控件各自独立（合成页
        的类别来自 sidecar，推理成片页的来自模型类别表）。
        """
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        overlay_check = QCheckBox(tr("叠加标签框"))
        overlay_check.setToolTip(tr("在画面里画出每张图的标注框"))
        overlay_check.stateChanged.connect(self._on_overlay_toggled)
        layout.addWidget(overlay_check)

        label_list = QListWidget()
        label_list.setObjectName(f"{attr}LabelList")
        label_list.setSelectionMode(QAbstractItemView.NoSelection)
        label_list.setFixedHeight(84)
        layout.addWidget(label_list)

        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addWidget(QLabel(tr("类别")))
        all_btn = QPushButton(tr("全选"))
        all_btn.setObjectName("optionsBtn")
        all_btn.setFixedHeight(22)
        tools.addWidget(all_btn)
        none_btn = QPushButton(tr("全不选"))
        none_btn.setObjectName("optionsBtn")
        none_btn.setFixedHeight(22)
        tools.addWidget(none_btn)
        tools.addStretch()
        layout.addLayout(tools)

        texts = QHBoxLayout()
        texts.setSpacing(12)
        show_label_check = QCheckBox(tr("类别名"))
        show_label_check.setChecked(True)
        texts.addWidget(show_label_check)
        show_score_check = QCheckBox(tr("置信度"))
        show_score_check.setChecked(True)
        texts.addWidget(show_score_check)
        texts.addStretch()
        layout.addLayout(texts)

        group = _OverlayGroup(overlay_check, label_list, all_btn, none_btn,
                              show_label_check, show_score_check)
        setattr(self, f"_{attr}_overlay", group)
        # 兼容既有属性名：合成页的控件与测试都按 compose_* 访问
        setattr(self, f"{attr}_overlay_check", overlay_check)
        setattr(self, f"{attr}_label_list", label_list)
        setattr(self, f"{attr}_all_btn", all_btn)
        setattr(self, f"{attr}_none_btn", none_btn)
        setattr(self, f"{attr}_show_label_check", show_label_check)
        setattr(self, f"{attr}_show_score_check", show_score_check)
        all_btn.clicked.connect(lambda: group.set_checked(True))
        none_btn.clicked.connect(lambda: group.set_checked(False))
        return box

    def _apply_style(self):
        t = ThemeManager.get_theme()
        self.setStyleSheet(f"""
            {ThemeManager.get_dialog_style()}
            QTabWidget::pane {{ border: 1px solid {t['border_color']};
                border-radius: 4px; top: -1px; }}
            QTabBar::tab {{ background-color: {t['panel_bg']};
                color: {t['text_secondary']}; padding: 5px 16px;
                border: 1px solid {t['border_color']}; border-bottom: none;
                border-top-left-radius: 4px; border-top-right-radius: 4px; }}
            QTabBar::tab:selected {{ color: {t['text_primary']};
                background-color: {t['widget_bg']}; }}
            QLabel {{ color: {t['text_secondary']}; }}
            QLabel#videoInfo {{ color: {t['text_primary']}; }}
            QLabel#videoHint {{ color: {t['accent']}; }}
            QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{
                background-color: {t['panel_bg']}; color: {t['text_primary']};
                border: 1px solid {t['border_color']}; border-radius: 4px;
                padding: 2px 6px;
            }}
            QPushButton {{ background-color: {t['panel_bg']}; color: {t['text_primary']};
                border: 1px solid {t['border_color']}; border-radius: 4px;
                padding: 3px 12px; }}
            QPushButton:hover {{ border-color: {t['accent']}; }}
            QPushButton:disabled {{ color: {t['text_secondary']}; }}
            QCheckBox {{ color: {t['text_secondary']}; padding: 2px; }}
            QListWidget#composeLabelList {{
                background-color: {t['panel_bg']}; color: {t['text_primary']};
                border: 1px solid {t['border_color']}; border-radius: 4px;
            }}
            QListWidget#composeLabelList::item {{ padding: 2px 4px; }}
            {ThemeManager.get_progress_style(text_visible=False)}
        """)

    # ---------- 对外接口 ----------

    def video_path(self):
        return self._video_path

    def images_dir(self):
        return self._compose_dir

    def has_manifest(self):
        return self._compose_manifest is not None

    def settings(self):
        """按 `action` 返回对应参数。

        抽帧：起始为 0 且结束为全片时按「全片」传 None——全片抽帧要读至
        EOF 核对实际帧数，传显式范围会丢掉这层检查。
        合成：有清单时只传清单路径（时长以清单为准），没有才传帧率。
        """
        if self.action == ACTION_RENDER:
            settings = {
                "video_path": self._video_path,
                "output_path": self.render_out_edit.text(),
            }
            render = self._render_overlay.options()
            if render is not None:
                settings["render"] = render
            settings["tracking"] = {
                "enabled": self.track_check.isChecked(),
                "iou": self.track_iou_spin.value(),
                "min_hits": self.min_hits_spin.value(),
                "max_misses": self.max_misses_spin.value(),
                "smooth": self.smooth_combo.currentData(),
            }
            settings["export_dataset"] = self.export_dataset_check.isChecked()
            settings["target_height"] = self.render_size_combo.currentData()
            settings["class_names"] = list(
                getattr(self, "_render_class_names", []) or [])
            return settings

        if self.action == ACTION_COMPOSE:
            start_index, end_index = self.compose_range()
            settings = {
                "images_dir": self._compose_dir,
                "output_path": self.compose_out_edit.text(),
                "start_index": start_index,
                "end_index": end_index,
            }
            # 合成只按文件名顺序走，不读 video_manifest.json：清单里的时长
            # 会让「多一张少一张」都得重抽一遍，而图片顺序本身就够用。
            settings["output_fps"] = self.compose_fps_spin.value()
            render = self.compose_overlay_settings()
            if render is not None:
                settings["render"] = render
            return settings

        start = self.start_spin.value()
        end = self.end_spin.value()
        full = start <= 1e-9 and self._info is not None and \
            abs(end - self._info.duration) <= 1e-6
        return {
            "video_path": self._video_path,
            "target_fps": self.fps_spin.value(),
            "start": None if full else start,
            "end": None if full else end,
            "image_format": self.format_combo.currentText(),
            "quality": int(self.quality_spin.value()),
            "target_height": self.extract_size_combo.currentData(),
        }

    def validate(self):
        """按当前动作校验；返回错误文案，通过则返回 None。"""
        if self.action == ACTION_RENDER:
            if not self._video_path:
                return tr("请先选择视频文件")
            if self._info is None:
                return self.render_hint_label.text() or tr("视频文件不存在")
            if not getattr(self, "_render_class_names", None):
                return tr("请先加载模型")
            if not self.render_out_edit.text():
                return tr("输出路径为空")
            return None

        if self.action == ACTION_COMPOSE:
            if not self._compose_dir:
                return tr("请先选择图片目录")
            if self._compose_manifest is None and self.compose_fps_spin.value() <= 0:
                return tr("每秒几帧必须为正数")
            return None

        if not self._video_path:
            return tr("请先选择视频文件")
        if self._info is None:
            return self.hint_label.text() or tr("视频文件不存在")
        if self.fps_spin.value() <= 0:
            return tr("帧率必须为正数")
        start, end = self.start_spin.value(), self.end_spin.value()
        if not (0.0 <= start < end <= self._info.duration + 1e-9):
            return tr("时间范围非法")
        return None

    # ---------- 抽帧页 ----------

    def _pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("选择视频"), self._video_path or "", VIDEO_FILTER)
        if not path:
            return
        self.probe_video(path)

    def set_video(self, path):
        """选好视频后同步探测并填默认值（调用方需要立刻拿到结果时用）。"""
        from ..engine import video_io

        self._video_path = path
        self.path_edit.setText(path)
        self.path_edit.setToolTip(path)
        try:
            info = video_io.probe(path)
        except video_io.VideoError as exc:
            self._apply_probe_failure(str(exc))
            return
        self._apply_probe_result(info)

    def probe_video(self, path):
        """选好视频后先回显路径，元数据在后台线程探测。

        `.dav` 实测一次探测 3 秒（跳末帧复核帧数），放按钮回调里界面就卡死。
        """
        self._video_path = path
        self.path_edit.setText(path)
        self.path_edit.setToolTip(path)
        self._info = None
        self.hint_label.setText(tr("正在读取视频信息..."))
        self.info_label.setText("")
        self.out_edit.setText("")
        self.extract_count_label.setText("")
        self._sync_extract_enabled()
        self._sync_render_enabled()

        from .inference_workers import VideoProbeWorker

        worker = VideoProbeWorker(path)
        self._probe_worker = worker
        # 不设 parent：弹窗先关掉时线程还在跑，交给它自己收尾，
        # 绑在弹窗上会在销毁时留下「线程仍在运行」的崩溃。
        # 同时登记到模块级集合：连续选两次视频时前一个线程不能被回收。
        _ACTIVE_PROBE_WORKERS.add(worker)
        worker.probed.connect(self._on_probed)
        worker.failed.connect(self._on_probe_failed)
        worker.finished.connect(
            lambda w=worker: self._release_probe_worker(w))
        worker.start()

    def _on_probed(self, info):
        # 旧视频的结果晚到时不覆盖当前选择（先选慢的、再选快的就会撞上）
        if info.path != self._video_path:
            return
        self._apply_probe_result(info)

    def _on_probe_failed(self, path, message):
        # 旧视频的失败晚到时不覆盖当前选择
        if path != self._video_path:
            return
        self._apply_probe_failure(message)

    def _release_probe_worker(self, worker):
        _ACTIVE_PROBE_WORKERS.discard(worker)
        if worker is getattr(self, "_probe_worker", None):
            self._probe_worker = None
        worker.deleteLater()

    def _apply_probe_failure(self, message):
        self._info = None
        self.hint_label.setText(message)
        self.info_label.setText("")
        self.out_edit.setText("")
        self.extract_count_label.setText("")
        self._sync_extract_enabled()
        self._sync_render_enabled()

    def _apply_probe_result(self, info):
        from ..engine import video_io

        self._info = info
        self.hint_label.setText("")
        self.info_label.setText(
            f"{info.width}×{info.height}  {info.fps:.3f} FPS  "
            f"{info.frame_count} 帧  {info.duration:.3f} 秒")
        # 抽帧不重复源帧：上限直接给源帧率，超出会被引擎钳制
        self.fps_spin.setMaximum(max(0.01, info.fps))
        self.fps_spin.setValue(min(max(1.0, 0.01), info.fps))
        self.start_spin.setMaximum(info.duration)
        self.end_spin.setMaximum(info.duration)
        self.end_spin.setValue(info.duration)
        self.out_edit.setText(video_io.output_dir_for(info.path))
        for name in ("extract_size_combo_refresh", "render_size_combo_refresh"):
            refresh = getattr(self, name, None)
            if refresh is not None:
                refresh()
        self._update_preview(info.path)
        self._update_extract_count()
        self._sync_extract_enabled()
        self._sync_render_enabled()

    def _update_extract_count(self):
        """报出实际会抽几张；参数不合法时说清是哪不对。"""
        from ..engine import video_io

        if self._info is None:
            self.extract_count_label.setText("")
            return
        try:
            count = video_io.estimate_extract_count(
                self._info, self.fps_spin.value(),
                start=self.start_spin.value(), end=self.end_spin.value())
        except video_io.VideoError:
            self.extract_count_label.setText(tr("时间范围非法"))
            return
        self.extract_count_label.setText(
            tr("extract_count").format(count=count))

    def _update_preview(self, path):
        """首帧缩略图；取不到就清空，不能因为预览影响主流程。"""
        from ..engine import video_io

        frame = video_io.preview_frame(path, max_width=PREVIEW_BOX[0],
                                       max_height=PREVIEW_BOX[1])
        if frame is None:
            self.preview_label.clear()
            return
        height, width = frame.shape[:2]
        rgb = frame[:, :, ::-1]
        image = QImage(rgb.tobytes(), width, height, width * 3,
                       QImage.Format_RGB888)
        # QImage 不持有字节，必须 copy()，否则缓冲区释放后画出来是花屏
        self.preview_label.setPixmap(QPixmap.fromImage(image.copy()))

    def dragEnterEvent(self, event):
        """拖视频进弹窗即选中；非视频不接，免得误把别的文件当视频。"""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                path = url.toLocalFile()
                if os.path.isfile(path) and \
                        os.path.splitext(path)[1].lower() in VIDEO_SUFFIXES:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path) and \
                    os.path.splitext(path)[1].lower() in VIDEO_SUFFIXES:
                self.probe_video(path)
                event.acceptProposedAction()
                return

    def _sync_extract_enabled(self):
        ready = self._info is not None and not self._running
        for widget in (self.fps_spin, self.start_spin, self.end_spin,
                       self.format_combo, self.quality_spin):
            widget.setEnabled(ready)
        self.pick_btn.setEnabled(not self._running)
        self.start_btn.setEnabled(ready)
        self._on_format_changed(self.format_combo.currentText())

    def _on_format_changed(self, text):
        # png 无损，质量参数只对 jpg 有意义
        self.quality_spin.setEnabled(
            self._info is not None and not self._running
            and text.lower() in ("jpg", "jpeg"))

    def _on_start_extract(self):
        self.action = ACTION_EXTRACT
        message = self.validate()
        if message:
            self.hint_label.setText(message)
            return
        self.start_requested.emit(ACTION_EXTRACT, self.settings())

    # ---------- 合成页 ----------

    def _pick_compose_dir(self):
        from ..core.config import SUPPORTED_IMAGE_EXTENSIONS  # noqa: F401
        path = QFileDialog.getExistingDirectory(
            self, tr("选择图片目录"), self._compose_dir or "")
        if not path:
            return
        self.set_compose_dir(path)

    def set_compose_dir(self, path):
        """选好目录后按文件名顺序列图，并推导输出路径。

        不再读 `video_manifest.json`：图片顺序本身就是合成顺序，清单里的时长
        只会让「多一张少一张」都重抽一遍。
        """
        from ..engine import video_io

        self._compose_dir = path
        self.compose_dir_edit.setText(path)
        self.compose_dir_edit.setToolTip(path)
        self.compose_hint_label.setText("")
        self._compose_manifest = None
        self._compose_plan = None

        try:
            images = video_io.list_sequence_images(path)
        except video_io.VideoError as exc:
            self.compose_hint_label.setText(str(exc))
            self.compose_info_label.setText("")
            self.compose_out_edit.setText("")
            self._fill_compose_labels([])
            self._sync_compose_enabled()
            return

        self._compose_images = images
        self.compose_info_label.setText(
            f"{tr('按文件名顺序合成')}：{len(images)} {tr('张图片')}")
        self.compose_fps_spin.setToolTip(tr("按每秒几帧合成，与清单无关"))
        # 来源定了才知道总共几张：范围重置为「0 到最后一张」
        self._set_compose_frame_count(len(self._compose_images or []))
        self._load_compose_labels()
        self.compose_out_edit.setText(self._compose_output_for(path))
        self._sync_compose_enabled()

    def _load_compose_labels(self):
        """扫 sidecar 列出可选类别；没有标注就禁用叠加，标注坏了只提示不拦合成。"""
        from ..engine import video_io

        try:
            labels = video_io.scan_sidecar_labels(self._compose_images)
        except video_io.VideoError as exc:
            self._fill_compose_labels([])
            self.compose_hint_label.setText(f"{tr('标注读不出来')}：{exc}")
            return
        self._fill_compose_labels(labels)

    def _fill_compose_labels(self, labels):
        """重建合成页的类别列表；有标注时主开关默认打开，因为默认行为是显示框。"""
        self._compose_overlay.fill(labels)

    def _compose_frame_count(self):
        """当前来源一共有多少张图；没有来源时 0。"""
        return len(self._compose_images or [])

    def _on_compose_range_changed(self, _value=None):
        """范围输入变化：夹在有效区间内，并挡住「起始 > 结束」。"""
        total = self._compose_frame_count()
        if total <= 0:
            return
        start = self.compose_start_spin.value()
        end = self.compose_end_spin.value()
        if start > end:
            # 谁被改成越界的就纠谁：把后改的那个拉回与另一个同值，而不是
            # 一律重置成 0/最后——用户改哪一头就保留哪一头。
            if self.sender() is self.compose_start_spin:
                self.compose_start_spin.setValue(end)
            else:
                self.compose_end_spin.setValue(start)
        self._update_compose_range_hint()

    def _update_compose_range_hint(self):
        total = self._compose_frame_count()
        if total <= 0:
            self.compose_range_lbl.setToolTip("")
            return
        start = self.compose_start_spin.value()
        end = self.compose_end_spin.value()
        self.compose_range_lbl.setToolTip(
            f"{tr('共')} {total} {tr('张，将合成第')} {start}–{end} {tr('张')}")

    def compose_range(self):
        """当前选择的范围 `(start, end)`，包含两端；无来源时 `(None, None)`。"""
        if self._compose_frame_count() <= 0:
            return None, None
        return self.compose_start_spin.value(), self.compose_end_spin.value()

    def _set_compose_frame_count(self, total):
        """来源变了：把范围重置为「0 到最后一张」（默认值取此）。"""
        total = int(total or 0)
        last = max(0, total - 1)
        # 先断开信号：这里只是重建量程，不该触发「越界纠正」把值改走
        for spin in (self.compose_start_spin, self.compose_end_spin):
            spin.blockSignals(True)
        self.compose_start_spin.setRange(0, last)
        self.compose_end_spin.setRange(0, last)
        self.compose_start_spin.setValue(0)
        self.compose_end_spin.setValue(last)
        for spin in (self.compose_start_spin, self.compose_end_spin):
            spin.blockSignals(False)
        enabled = total > 0
        self.compose_start_spin.setEnabled(enabled)
        self.compose_end_spin.setEnabled(enabled)
        self._update_compose_range_hint()

    def _on_overlay_toggled(self, _state=None):
        """两页的叠加主开关都会触发：各自刷新各自的可用状态。"""
        self._sync_compose_enabled()
        self._sync_render_enabled()

    def selected_labels(self):
        """合成页勾选的类别名列表（顺序跟列表一致）。"""
        return self._compose_overlay.selected()

    def _compose_output_for(self, images_dir):
        """输出视频路径：图片目录同级，`<目录名>.mp4`；重名时加序号。"""
        parent = os.path.dirname(os.path.abspath(images_dir))
        stem = os.path.basename(os.path.abspath(images_dir)) or "compose"
        candidate = os.path.join(parent, f"{stem}.mp4")
        index = 2
        while os.path.exists(candidate):
            candidate = os.path.join(parent, f"{stem}_{index}.mp4")
            index += 1
        return candidate

    def _sync_compose_enabled(self):
        ready = bool(self._compose_dir) and (
            self._compose_manifest is not None or bool(self.compose_info_label.text()))
        idle = not self._running
        # 有清单时不用填帧率：时长以清单为准，填了也不采用
        self.compose_fps_spin.setEnabled(ready and self._compose_manifest is None
                                        and idle)
        self.compose_pick_btn.setEnabled(idle)
        self.compose_btn.setEnabled(ready and idle)
        # 有清单时 spin 里显示的是清单算出来的实际帧率，只是不能改
        if self._compose_manifest is not None:
            self.compose_fps_spin.setToolTip(
                tr("有清单时按清单时长，实际帧率如上"))
        else:
            self.compose_fps_spin.setToolTip(tr("无清单时按每秒几帧合成"))

        # 叠加：没标注就没得画；关掉主开关时子选项一并禁用，避免误以为还在画
        has_labels = self.compose_label_list.count() > 0
        self.compose_overlay_check.setEnabled(ready and has_labels and idle)
        if not has_labels:
            self.compose_overlay_check.setChecked(False)
        overlay = (ready and has_labels and idle
                   and self.compose_overlay_check.isChecked())
        for widget in self._compose_overlay.widgets():
            widget.setEnabled(overlay)

    def compose_overlay_settings(self):
        """合成页的叠加参数；不叠加（或没有类别可选）时返回 None。

        名字带 compose 是因为两页各有一组叠加控件：合成页的类别来自
        sidecar 标注、推理成片页的来自模型类别表。叫 render_settings 会
        让人以为是推理成片页的参数。

        `labels` 用列表而不是集合：空列表 = 一个都不画，与 None（全画）
        区分开，引擎那边靠这个区分。

        这里只看「有没有得画」和用户的勾选，不看控件的 enabled 状态：
        任务在跑时控件是禁用的，而 `settings()` 恰好可能在那之后被调用。
        """
        return self._compose_overlay.options()

    # ---------- 推理成片页 ----------

    def set_detector_info(self, class_names=None, model_name=""):
        """告诉弹窗当前加载的模型与类别表（推理成片页据此列类别）。

        弹窗是每次新建的，所以打开时由主窗口灌一次；模型没加载就传空，
        页面会禁用开始按钮并说明原因。

        类别来自模型（不是 sidecar），所以直接填列表、默认全勾上，
        即把模型识别到的类别全部绘制出来。
        """
        self._render_class_names = [str(n) for n in (class_names or [])]
        self._render_model_name = model_name or ""
        group = self._render_overlay
        group.label_list.clear()
        if self._render_class_names:
            group.fill({name: 0 for name in self._render_class_names})
        else:
            group.overlay_check.setChecked(False)
        self._sync_render_enabled()

    def _sync_render_enabled(self):
        """推理成片页的可用状态：要有源视频、有模型、不在跑任务。"""
        has_model = bool(getattr(self, "_render_class_names", None))
        ready = self._info is not None and has_model and not self._running

        self.render_pick_btn.setEnabled(not self._running)
        self.render_btn.setEnabled(ready)
        self.render_path_edit.setText(self._video_path)
        if self._info is not None:
            info = self._info
            self.render_info_label.setText(
                f"{info.width}×{info.height}  {info.fps:.3f} FPS  "
                f"{info.frame_count} 帧  {info.duration:.3f} 秒")
            self.render_out_edit.setText(self._render_output_for(self._video_path))
        else:
            self.render_info_label.setText("")
            self.render_out_edit.setText("")

        if has_model:
            self.render_model_label.setText(
                f"{tr('模型')}: {getattr(self, '_render_model_name', '') or '-'}"
                f"  {tr('类别')}: {len(self._render_class_names)}")
        else:
            self.render_model_label.setText(tr("尚未加载模型"))
        self.render_model_hint_label.setVisible(not has_model)

        # 类别来自模型，不像合成页那样需要扫 sidecar：有模型就有类别可选
        group = self._render_overlay
        group.overlay_check.setEnabled(ready)
        overlay = ready and group.overlay_check.isChecked()
        for widget in group.widgets():
            widget.setEnabled(overlay)

        # 任务在跑时锁住新增开关；跟踪关闭时联动置灰由 _apply_tracking_enabled 处理
        for widget in (self.track_check, self.export_dataset_check):
            widget.setEnabled(not self._running)
        self._apply_tracking_enabled(self.track_check.isChecked())
        self._update_dataset_hint()

    def _render_output_for(self, video_path):
        """推理成片的输出：视频同级 `<主名>_render.mp4`，重名加序号。"""
        parent = os.path.dirname(os.path.abspath(video_path))
        stem = os.path.splitext(os.path.basename(video_path))[0] or "render"
        candidate = os.path.join(parent, f"{stem}_render.mp4")
        index = 2
        while os.path.exists(candidate):
            candidate = os.path.join(parent, f"{stem}_render_{index}.mp4")
            index += 1
        return candidate

    def _on_start_render(self):
        self.action = ACTION_RENDER
        message = self.validate()
        if message:
            self.render_hint_label.setText(message)
            return
        self.start_requested.emit(ACTION_RENDER, self.settings())

    def _on_start_compose(self):
        self.action = ACTION_COMPOSE
        message = self.validate()
        if message:
            self.compose_hint_label.setText(message)
            return
        self.start_requested.emit(ACTION_COMPOSE, self.settings())

    def showEvent(self, event):
        super().showEvent(event)
        center_on_parent(self, self.parent())
        sync_titlebar(self)
