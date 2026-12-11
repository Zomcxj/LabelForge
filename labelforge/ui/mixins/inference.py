# 推理接线：工具栏图标、模型参数行、单图与批量推理。
import copy
import os

from ..i18n import t as tr
from ...engine.inference_scope import MODE_FULL

INFERENCE_SOURCE = "inference"


class InferenceMixin:
    # ---------- 模型参数行 ----------

    def _inference_allowed_by_mode(self):
        # 当前模式允许推理吗——贴图模式一律不准。
        return getattr(self, 'edit_mode', 'annotate') != 'paste'

    def _toggle_model_row(self):
        # 第一个图标：显示/隐藏参数行；关掉后不能推理。
        if not self._inference_allowed_by_mode():
            self.status_label.setText(tr("贴图模式下不可推理，请切回标注模式"))
            return
        row = self._ensure_model_row()
        if row.isVisible():
            row.hide()
        else:
            row.show()
        self._update_inference_buttons()

    def _sync_model_row_to_edit_mode(self):
        # 贴图模式自动收起参数行并停用推理，切回标注模式再恢复。
        row = getattr(self, 'model_row', None)
        if row is None:
            return
        if getattr(self, 'edit_mode', 'annotate') == 'paste':
            if row.isVisible():
                self._model_row_open_before_paste = True
            row.hide()
        elif getattr(self, '_model_row_open_before_paste', False):
            row.show()
            self._model_row_open_before_paste = False
        self._update_inference_buttons()

    # ---------- 加载模型 ----------

    def _load_inference_model(self):
        # 选 .onnx 并后台加载；成功后填入参数行、启用两个推理图标。
        if getattr(self, '_busy', False):
            return
        if getattr(self, '_model_worker', None) is not None:
            return
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self, tr("选择 ONNX 模型"), "", "ONNX (*.onnx)")
        if not path:
            return
        from ...engine.onnx_inference import runtime_available
        if not runtime_available():
            self._inference_warn(tr("未安装 onnxruntime，无法执行推理"))
            return
        self.status_label.setText(tr("正在加载模型..."))
        saved = self._saved_inference_settings()
        self._load_model_with_names(path, self._saved_class_names(path), saved)

    def _saved_inference_settings(self):
        # 上次用过的输入尺寸与任务；阈值与窗口参数另有来源，这里不给。
        from ...core import config_manager
        settings = config_manager.load_all().get('inference_settings') or {}
        return {
            "input_size": settings.get("input_size"),
            "task": settings.get("task") or "auto",
        }

    def _saved_class_names(self, model_path):
        # 优先用同级同名 txt；没有就交给 worker 读元数据。
        from ...engine import inference_task
        from ..inference_workers import read_saved_class_names
        path = inference_task.sidecar_class_names_path(model_path)
        return read_saved_class_names(path)

    def _load_model_with_names(self, model_path, class_names, settings=None):
        from ..inference_workers import ModelLoadWorker

        worker = ModelLoadWorker(model_path, class_names, settings, self)
        worker.loaded.connect(self._on_model_loaded)
        worker.need_class_names.connect(self._on_class_names_needed)
        worker.failed.connect(self._on_model_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_model_worker(w))
        self._model_worker = worker
        worker.start()

    def _on_class_names_needed(self, model_path, suggested_path,
                               expected_count=None):
        # 同级没有 txt 且模型也没有类别表：需手动输入并写入同级同名 txt。
        from ..inference_workers import class_names_prompt

        self.status_label.setText(tr("模型缺少类别信息"))
        written = class_names_prompt(self, model_path, suggested_path,
                                     expected_count=expected_count)
        if not written:
            self._detector = None
            self._update_inference_buttons()
            self.status_label.setText(tr("未提供类别信息，无法推理"))
            return
        self._load_model_with_names(model_path, self._saved_class_names(model_path))

    def _cleanup_model_worker(self, worker):
        if worker is getattr(self, '_model_worker', None):
            self._model_worker = None
        worker.deleteLater()

    def _on_model_loaded(self, detector, size, source):
        from ...engine.onnx_inference import FORMAT_V26

        self._detector = detector
        self._model_size = size
        try:
            self._model_format = (detector.resolve_format()
                                  if detector.resolve_task() == "det" else None)
        except Exception as exc:      # noqa: BLE001 - 解析失败按加载失败处理
            # worker 已先校验过一次；这里是兜底，绝不能让异常冒到主线程
            self._on_model_failed(str(exc))
            return
        # 快照在 `_start_inference` 里按当次任务记。
        row = self._ensure_model_row()
        row.set_model(
            os.path.basename(detector.model_path), detector.conf_threshold,
            detector.iou_threshold, size, detector.active_providers,
            dynamic=detector.is_dynamic_input(),
            end2end=self._model_format == FORMAT_V26,
            resolved_task=detector.resolve_task())
        row.set_task(detector.task, detector.resolve_task())
        # 贴图模式下不该把参数行又弹出来；
        # 走 mode-aware 的同步，标注模式才会真的 show。
        if getattr(self, 'edit_mode', 'annotate') == 'paste':
            row.hide()
        else:
            row.show()
        self._class_filter = None
        self._refresh_filter_button()
        # 范围回到全图：ROI 是画布上的临时区域，换模型后不该沿用上一个范围
        self._scope_mode = MODE_FULL
        self._window_spec = self._effective_window_spec()
        self._refresh_scope_button()
        self._update_inference_buttons()
        self.status_label.setText(
            f"{tr('模型加载完成')}: {os.path.basename(detector.model_path)}")
        self._save_inference_settings()

    def _on_model_failed(self, message):
        self._detector = None
        self._update_inference_buttons()
        self.status_label.setText(tr("模型加载失败"))
        self._inference_warn(message)

    def _ensure_model_row(self):
        # 把参数行插到画布上方（只建一次）。
        row = getattr(self, 'model_row', None)
        if row is not None:
            return row
        from ..model_row import ModelRow
        row = ModelRow(self)
        row.thresholds_changed.connect(self._on_model_thresholds_changed)
        row.input_size_changed.connect(self._on_model_size_changed)
        row.task_changed.connect(self._on_model_task_changed)
        row.load_requested.connect(self._load_inference_model)
        row.filter_requested.connect(self._open_class_filter)
        row.scope_requested.connect(self._open_scope_panel)
        row.closed.connect(self._update_inference_buttons)
        self.model_row = row
        layout = getattr(self, '_canvas_layout', None)
        if layout is not None:
            layout.insertWidget(0, row)
        return row

    # ---------- 类别筛选 ----------

    def _all_class_names(self):
        detector = getattr(self, '_detector', None)
        return [str(n) for n in (getattr(detector, 'class_names', None) or [])]

    def _open_class_filter(self):
        # 打开类别勾选面板；确定后更新筛选集合。
        detector = getattr(self, '_detector', None)
        if detector is None:
            self.status_label.setText(tr("请先加载模型"))
            return
        from ..class_filter_panel import ClassFilterPanel

        panel = getattr(self, '_class_filter_panel', None)
        if panel is None:
            panel = ClassFilterPanel(self)
            panel.selection_changed.connect(self._on_class_filter_changed)
            self._class_filter_panel = panel
        panel.retranslate()
        panel.set_class_names(detector.class_names)
        # 没设过筛选就按全选显示：默认全部保留
        current = getattr(self, '_class_filter', None)
        panel.set_selection(current if current is not None
                            else detector.class_names)
        panel.exec_()

    def _on_class_filter_changed(self, selected):
        self._class_filter = {str(name) for name in (selected or [])}
        self._refresh_filter_button()
        self._save_inference_settings()

    def _refresh_filter_button(self):
        row = getattr(self, 'model_row', None)
        if row is None:
            return
        row.set_filter_summary(self._checked_classes(), len(self._all_class_names()))

    def _checked_classes(self):
        # 当前勾选的类别；没设过就视为全选。
        current = getattr(self, '_class_filter', None)
        if current is None:
            return set(self._all_class_names())
        return set(current)

    def _filter_for_run(self):
        # 传给引擎的筛选集合；None 表示不过滤。
        names = self._all_class_names()
        if not names:
            return None
        selected = self._checked_classes()
        if selected >= set(names):
            return None
        return selected

    def _on_model_thresholds_changed(self, conf, iou):
        # 阈值即时生效：写回 detector 即可，不必重新加载模型。
        detector = getattr(self, '_detector', None)
        if detector is None:
            return
        detector.set_thresholds(conf, iou)
        self._save_inference_settings()

    def _on_model_size_changed(self, width, height):
        # 输入尺寸即时生效；静态轴模型的尺寸由模型自身决定。
        detector = getattr(self, '_detector', None)
        if detector is None:
            return
        detector.set_input_size((width, height))
        self._save_inference_settings()

    def _on_model_task_changed(self, task):
        # 任务下拉改动：只换后处理，不重建会话。
        detector = getattr(self, '_detector', None)
        if detector is None:
            return
        try:
            detector.set_task(task)
            resolved = detector.resolve_task()
        except Exception as exc:
            self._inference_warn(str(exc))
            return
        row = getattr(self, 'model_row', None)
        if row is not None:
            row.set_resolved_task(resolved)
        self._save_inference_settings()

    # ---------- 推理范围 ----------

    def _open_scope_panel(self):
        # 打开范围面板（非模态）；确定后更新范围与窗口参数。
        if getattr(self, '_detector', None) is None:
            self.status_label.setText(tr("请先加载模型"))
            return
        from ..scope_panel import ScopePanel

        panel = getattr(self, '_scope_panel', None)
        if panel is None:
            panel = ScopePanel(parent=self)
            panel.region_delete_requested.connect(self._delete_scope_region)
            panel.add_region_requested.connect(self._on_add_region_requested)
            panel.region_lock_toggled.connect(self._on_region_lock_toggled)
            panel.finished_ok.connect(self._on_scope_panel_closed)
            panel.overlay_changed.connect(self._on_scope_overlay_changed)
            self._scope_panel = panel
        # 经 `overlay_changed` 回调 `_on_scope_overlay_changed`，而那里会读
        # 面板当时的 mode 写回 `_scope_mode`——面板此刻还停在构造默认值
        wanted_mode = getattr(self, '_scope_mode', MODE_FULL)
        # 装配期间 `overlay_changed` 会连发多次（`set_windows`/`set_regions`/
        # 同步一次（见方法末尾）。
        self._scope_panel_configuring = True
        self._scope_panel_open = True
        try:
            panel.set_windows(self._effective_window_spec())
            panel.set_regions(self._region_boxes())
            panel.set_reference(self._reference_image_size())
            panel.set_anchor_rect(self._scope_anchor_rect())
            panel.retranslate()
            panel.set_mode(wanted_mode)
        finally:
            self._scope_panel_configuring = False
        # 装配完再按最终状态同步一次：模式、窗口参数、区域编辑态、画布提示。
        self._scope_mode = panel.mode()
        self._scope_window_spec = panel.window_spec()
        self._window_spec = panel.window_spec()
        self._scope_reference_size = self._reference_image_size()
        self._sync_scope_region_display()
        panel.show()
        panel.raise_()
        panel.activateWindow()

    def _scope_anchor_rect(self):
        from PySide6.QtCore import QRect

        label = getattr(self, 'label_group', None)
        bg = getattr(self, 'bg_list_group', None)
        if label is not None:
            try:
                top_left = label.mapTo(self, label.rect().topLeft())
            except (AttributeError, TypeError):
                top_left = None
            if top_left is not None:
                # 宽度取侧栏的（面板比标签区宽，向右溢出到空白区域）；
                # 该宽度只用于给 place_within 定位左上角并计算水平中心线，
                # 取侧栏宽度更稳定。
                width = bg.width() if bg is not None else label.width()
                height = label.height()
                return QRect(top_left.x(), top_left.y(),
                             max(1, width), max(1, height))

        # 拿不到标签管理区：退回整条侧栏，至少别盖画布
        side = getattr(self, '_side_panel_geometry', None)
        return side() if callable(side) else None

    def _on_scope_overlay_changed(self):
        # 面板状态变化后，重画主画布上的滑窗网格与区域轮廓。
        panel = getattr(self, '_scope_panel', None)
        if panel is not None:
            # 那时只重画画布，状态由 `_open_scope_panel` 装配完统一落。
            if not getattr(self, '_scope_panel_configuring', False):

                self._scope_window_spec = panel.window_spec()
                self._scope_mode = panel.mode()
                self._window_spec = panel.window_spec()
        self._sync_scope_region_display()

    def _on_add_region_requested(self):
        canvas = getattr(self, 'canvas', None)
        if canvas is None or not hasattr(canvas, '_start_add_region'):
            return
        if getattr(self, 'region_fixed', False):
            self.status_label.setText(tr("区域已固定，先解锁再添加"))
            return
        canvas._start_add_region()
        self.status_label.setText(tr("在图上拖动即可添加区域"))

    def _on_region_lock_toggled(self, index, locked):
        # 面板某条区域的锁按钮被切换：写到画布那条区域上并刷新。
        canvas = getattr(self, 'canvas', None)
        if canvas is None or not hasattr(canvas, 'set_region_locked'):
            return
        if not canvas.set_region_locked(index, locked):
            return
        panel = getattr(self, '_scope_panel', None)
        if panel is not None:
            panel.set_regions(self._region_boxes())
        self._refresh_scope_button()

    def _on_scope_panel_closed(self, accepted):
        # 面板关闭（只剩右上角 X 这一条路径）：撤掉画布上的范围提示。
        self._scope_panel_open = False
        canvas = getattr(self, 'canvas', None)
        if canvas is not None and hasattr(canvas, '_cancel_region_drawing'):
            # 面板关掉时若正等着画区域，把它收掉：绘制态是面板按钮开的，
            canvas._cancel_region_drawing()
        self._sync_scope_region_display()
        self._save_inference_settings()
        self._refresh_scope_button()

    def _on_region_changed(self):
        # 区域增删/落笔后回调：刷新状态栏、区域明细与范围摘要。
        self._refresh_scope_button()
        panel = getattr(self, '_scope_panel', None)
        if panel is not None:
            # 用 set_regions（而不是只报个数）：面板要显示每条区域的坐标，
            # 画完一个就该在列表里看到新的一行。
            #
            # 只有推理区域有面板：贴图区域在画布上直接增删，没有面板要同步，
            # 这里不必按模式分流。
            panel.set_regions(self._region_boxes())
        self.status_label.setText(tr("区域绘制结束"))

    def _delete_scope_region(self, index):
        # 删除面板里第 index 条区域，并同步画布与列表。
        regions = getattr(self, 'region_boxes', None)
        if not isinstance(regions, list) or not (0 <= index < len(regions)):
            return
        canvas = getattr(self, 'canvas', None)
        delete = getattr(canvas, '_delete_region', None)
        if callable(delete):
            delete(index)
        else:
            regions.pop(index)
        panel = getattr(self, '_scope_panel', None)
        if panel is not None:
            panel.set_regions(self._region_boxes())
        if canvas is not None and hasattr(canvas, 'update'):
            canvas.update()
        self._refresh_scope_button()

    def _region_boxes(self):
        # 画布上的临时区域；没有则为空表。
        boxes = getattr(self, 'region_boxes', None)
        return list(boxes) if isinstance(boxes, list) else []

    def _reference_image_size(self):
        # ROI 是相对当前显示图量的；拿不到尺寸时返回 None。
        image = getattr(self, 'current_background', None)
        if image is None:
            return None
        try:
            width, height = int(image.width()), int(image.height())
        except (AttributeError, TypeError, ValueError):
            return None
        return (width, height) if width > 0 and height > 0 else None

    def _scope_for_run(self):
        # 启动任务时的范围快照；全图返回 None。
        from ...engine.inference_scope import (
            MODE_ROI, MODE_WINDOW, ScopeError, normalize_scope,
        )

        mode = getattr(self, '_scope_mode', MODE_FULL)
        if mode == MODE_FULL:
            return None
        scope = {"mode": mode}
        if mode == MODE_WINDOW:
            windows = self._window_spec_for_run()
            # 目前不可达：`_window_spec_for_run()` 三条分支都返回非空表。
            # 空窗口表进入后台任务。
            if not windows:
                raise ScopeError("滑窗范围缺少窗口参数")
            scope["windows"] = dict(windows)
        if mode == MODE_ROI:
            regions = self._region_boxes()
            if not regions:
                raise ScopeError(tr("没有可用区域，请先画好区域"))
            # `normalize_scope()` 内部也会 deepcopy 两次，结果一样。
            scope["regions"] = copy.deepcopy(regions)
            reference = self._reference_image_size()
            if reference:
                scope["reference_size"] = reference
        # 用参考图尺寸先验一次，非法参数在启动时就报错，不留到后台
        return normalize_scope(scope, self._reference_image_size() or (1, 1))

    def _refresh_scope_button(self):
        row = getattr(self, 'model_row', None)
        self._sync_scope_region_display()
        if row is None:
            return
        from ...engine.inference_scope import (
            MODE_ROI, MODE_WINDOW,
        )

        mode = getattr(self, '_scope_mode', MODE_FULL)
        if mode == MODE_FULL:
            row.set_scope_summary(tr("全图"))
            return
        names = {MODE_WINDOW: "滑窗", MODE_ROI: "区域"}
        detail = ""
        if mode == MODE_WINDOW:
            spec = getattr(self, '_window_spec', None) or {}
            if spec:
                detail = f" {spec.get('w')}×{spec.get('h')}/{spec.get('overlap')}"
        row.set_scope_summary(tr(names[mode]), detail)

    def _sync_scope_region_display(self):
        from ...engine.inference_scope import MODE_ROI

        mode = getattr(self, '_scope_mode', MODE_FULL)
        self._show_scope_regions = (bool(getattr(self, '_scope_panel_open', False))
                                    and mode == MODE_ROI)
        canvas = getattr(self, 'canvas', None)
        if canvas is not None and hasattr(canvas, 'update'):
            canvas.update()

    # ---------- 推理 ----------

    def _run_inference_current(self):
        # 只推理当前显示图。
        index = self.current_background_index
        if index < 0 or not getattr(self, 'background_images', None):
            self.status_label.setText(tr("请先加载数据集"))
            return
        self._start_inference([index], current_only=True)

    def _run_inference_from_here(self):
        # 从当前位置推理到目标张号（张数范围），弹出进度小窗。
        images = getattr(self, 'background_images', None) or []
        start = max(0, self.current_background_index)
        if not images or start >= len(images):
            self.status_label.setText(tr("请先加载数据集"))
            return
        target = self._batch_to_index()
        if target is None:
            indices = list(range(start, len(images)))
        else:
            # 目标是 1 基张号 → 0 基下标；与起点构成闭区间，方向自动决定，
            end = min(max(0, target - 1), len(images) - 1)
            low, high = (end, start) if end < start else (start, end)
            indices = list(range(low, high + 1))
        if not indices:
            return
        self._start_inference(indices, current_only=False)

    def _batch_to_index(self):
        # 参数行里的目标张号（1 基）；未填/为 0 时返回 None（表示到末尾）。
        row = getattr(self, 'model_row', None)
        getter = getattr(row, 'batch_to_target', None)
        if not callable(getter):
            return None
        try:
            value = int(getter())
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _start_inference(self, indices, current_only):
        if getattr(self, '_busy', False):
            return
        if getattr(self, '_run_worker', None) is not None:
            return
        detector = getattr(self, '_detector', None)
        if detector is None:
            self._inference_warn(tr("请先加载模型"))
            return
        if not self._inference_allowed_by_mode():
            self.status_label.setText(tr("贴图模式下不可推理，请切回标注模式"))
            return
        row = getattr(self, 'model_row', None)
        if row is not None and not row.isVisible():
            self.status_label.setText(tr("模型参数行已关闭，无法推理"))
            return
        images = getattr(self, 'background_images', None) or []
        paths = [images[i] for i in indices if 0 <= i < len(images)]
        if not paths:
            return
        from ...engine.inference_scope import MODE_ROI, ScopeError
        from ..inference_workers import InferenceWorker

        # 范围在启动时定稿：非法配置（没画区域、窗口参数坏）在这里就拦下，
        try:
            scope = self._scope_for_run()
        except ScopeError as exc:
            self.status_label.setText(tr("推理范围无效"))
            self._inference_warn(str(exc))
            return
        if scope is not None and scope.get("mode") == MODE_ROI:
            self._note_scope_replace(scope)

        self._save_inference_settings()
        # 跑到一半换了数据集时迟到的结果。
        #
        # 明明显示检测到框，却一张都没保存。
        self._inference_dataset = tuple(images)
        # 逐张收尾用的三个集合必须每轮重置：若前一次异常结束（比如加载模型
        # 失败、或另一个 worker 抢先），收尾没跑到就留下了旧键，新的一轮会把
        self._batch_handled_keys = set()
        self._batch_written_keys = set()
        self._batch_write_failed = set()
        worker = InferenceWorker(
            paths, indices, detector, self._filter_for_run(), scope=scope,
            parent=self)
        self._run_worker = worker
        self._update_inference_buttons()
        if current_only:
            worker.finished_ok.connect(self._on_single_finished)
        else:
            progress = self._ensure_progress_dialog()
            progress.set_total(len(paths))
            progress.cancelled.connect(worker.cancel)
            worker.progress.connect(progress.set_progress)
            # 逐张写盘：跑完一张就落地一张，json 一张张出来、圆点逐个变绿，
            # 取消或崩溃时已完成的图不会白跑。
            worker.result_ready.connect(self._on_result_ready)
            worker.finished_ok.connect(self._on_batch_finished)
            progress.show()
        worker.failed.connect(self._on_inference_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_run_worker(w))
        worker.start()

    def _on_result_ready(self, key, result):
        # 单张结果落地：写盘 + 刷新该行的状态圆点。
        if self._inference_dataset_changed():
            return
        if getattr(self, '_is_delete_view', False):
            return
        if result.error:
            return
        if key == self.current_background_index:
            # 当前图走正常保存流程：内存、画布、撤销快照、写盘、圆点一次到位
            self._batch_handled_keys = set(
                getattr(self, '_batch_handled_keys', ())) | {key}
            if self._apply_inference_to_current(result, self._replace_mode()):
                self._batch_written_keys = set(
                    getattr(self, '_batch_written_keys', ())) | {key}
            return
        from ...engine.inference_task import (InferenceError, merge_boxes,
                                             write_one_result)

        memory = getattr(self, 'detection_boxes_dict', None) or {}
        self._batch_handled_keys = set(
            getattr(self, '_batch_handled_keys', ())) | {key}
        replace_auto = self._replace_mode()
        class_filter = self._filter_for_run()
        # 合并一次，磁盘与内存用同一份结果：`write_one_result` 内部也按
        # 同样的参数合并，所以两者不会分叉。
        merged = merge_boxes(memory.get(key), result.boxes,
                             replace_auto=replace_auto,
                             class_filter=class_filter)
        try:
            wrote = write_one_result(result, existing=memory.get(key),
                                     replace_auto=replace_auto,
                                     class_filter=class_filter)
        except InferenceError:
            self._batch_write_failed = set(
                getattr(self, '_batch_write_failed', ())) | {key}
        else:
            if wrote:
                self._batch_written_keys = set(
                    getattr(self, '_batch_written_keys', ())) | {key}
            # 内存缓存同步：切图时的 `_load_detection_boxes_for_index` 只要
            # 发现缓存非空就直接用缓存、不读盘，所以这里不更新的话，切回这张图
            # 看到的还是跑批之前的旧框（圆点却是绿的）。
            if self.detection_boxes_dict is not None:
                self.detection_boxes_dict[key] = list(merged)
        self._refresh_background_item_status(key, result.path)

    def _note_scope_replace(self, scope):
        # 区域范围 + 覆盖模式时在状态栏提醒：区域外的旧自动框也会被删掉。
        if not self._replace_mode():
            return
        self.status_label.setText(
            f"{tr('区域')}: {tr('覆盖会替换本图全部旧自动框，区域之外的也会被删除')}")

    def _cleanup_run_worker(self, worker):
        if worker is getattr(self, '_run_worker', None):
            self._run_worker = None
        worker.deleteLater()
        self._update_inference_buttons()

    def _on_inference_failed(self, message):
        self._close_progress_dialog()
        self.status_label.setText(tr("推理失败"))
        self._inference_warn(message)

    def _on_single_finished(self, results):
        self._apply_inference_results(results, self._replace_mode())
        self._update_inference_buttons()

    def _on_batch_finished(self, results):
        self._close_progress_dialog()
        # 逐张处理过的键：收尾时不能再处理一遍（补充模式会写重复框）
        handled = set(getattr(self, '_batch_handled_keys', ()))
        written = set(getattr(self, '_batch_written_keys', ()))
        failed = set(getattr(self, '_batch_write_failed', ()))
        self._batch_handled_keys = set()
        self._batch_written_keys = set()
        self._batch_write_failed = set()
        self._apply_inference_results(results, self._replace_mode(),
                                      skip_indices=handled,
                                      written_indices=written,
                                      failed_indices=failed)
        # 收尾统一刷新：取消时已跑完的图也必须当场变绿，
        # 不能等切到那张图才更新。
        #
        # 这里按最终磁盘状态再刷一遍是幂等的，成本只是一次 json 解析。
        self._refresh_batch_rows(results)
        self._update_inference_buttons()

    def _refresh_batch_rows(self, results):
        # 按磁盘最终状态刷新本轮涉及到的行的圆点，并同步当前图画布。
        refreshed = False
        for key in list(results.keys()):
            path = getattr(results[key], 'path', None)
            if not path and 0 <= key < len(getattr(self, 'background_images', ()) or ()):
                path = self.background_images[key]
            if not path:
                continue
            self._refresh_background_item_status(key, path)
            refreshed = True
        if refreshed:
            self._sync_current_boxes_from_cache()

    def _sync_current_boxes_from_cache(self):
        # 把当前图的框从逐图缓存回灌到画布（数据集没换时）。
        if self._inference_dataset_changed():
            return
        if getattr(self, '_is_delete_view', False):
            return
        index = getattr(self, 'current_background_index', -1)
        cache = getattr(self, 'detection_boxes_dict', None) or {}
        if not (0 <= index < len(getattr(self, 'background_images', ()) or ())):
            return
        if index not in cache:
            return
        boxes = list(cache.get(index) or [])
        if len(boxes) == len(self.detection_boxes or []):
            return
        self.detection_boxes = boxes
        canvas = getattr(self, 'canvas', None)
        if canvas is not None:
            canvas.selected_box = None
            canvas.selected_boxes = []
            if hasattr(canvas, 'update_status_label'):
                canvas.update_status_label()
            canvas.update()
        self.update_label_list()

    def _replace_mode(self):
        row = getattr(self, 'model_row', None)
        return bool(row is not None and row.replace_mode())

    def _update_inference_buttons(self):
        # 参数行开着、有模型、且当前模式允许推理才让推理。
        detector = getattr(self, '_detector', None)
        busy = getattr(self, '_run_worker', None) is not None
        row = getattr(self, 'model_row', None)
        row_open = bool(row is not None and row.isVisible())
        ready = (detector is not None and not busy and row_open
                 and self._inference_allowed_by_mode())
        for name in ('model_single_btn', 'model_all_btn'):
            button = getattr(self, name, None)
            if button is not None:
                button.setEnabled(ready)
        sync = getattr(row, 'set_batch_to_range', None)
        if callable(sync):
            sync(len(getattr(self, 'background_images', None) or []))

    # ---------- 进度小窗 ----------

    def _ensure_progress_dialog(self):
        dialog = getattr(self, '_progress_dialog', None)
        if dialog is None:
            from ..inference_progress import InferenceProgressDialog
            dialog = InferenceProgressDialog(self)
            self._progress_dialog = dialog
        return dialog

    def _close_progress_dialog(self):
        dialog = getattr(self, '_progress_dialog', None)
        if dialog is not None:
            dialog.reset()
            dialog.hide()

    # ---------- 结果应用 ----------

    def _inference_warn(self, message):
        from ..dialog_helpers import warning
        warning(self, tr("错误"), message)

    def _apply_inference_results(self, results, replace_auto, skip_indices=(),
                                 written_indices=(), failed_indices=()):
        # 整批结束后的收尾：汇总提示。
        if self._inference_dataset_changed():
            self.status_label.setText(tr("数据集已切换，推理结果已丢弃"))
            return
        if getattr(self, '_is_delete_view', False):
            return

        skip = set(skip_indices)
        current = self.current_background_index
        current_result = results.get(current)
        wrote_current = False
        if (current_result is not None and not current_result.error
                and current not in skip):
            wrote_current = self._apply_inference_to_current(
                current_result, replace_auto)

        written = len(set(written_indices)) + (1 if wrote_current else 0)
        failed = len(set(failed_indices))
        total_boxes = sum(len(r.boxes) for r in results.values() if not r.error)
        text = (f"{tr('推理完成')}: {len(results)} {tr('张图')} · "
                f"{total_boxes} {tr('个框')} · {written} {tr('张已写入')}")
        if failed:
            text += f" · {failed} {tr('张写入失败')}"
        self.status_label.setText(text)
        self._dataset_stats_dirty = True

    def _apply_inference_to_current(self, result, replace_auto):
        # 当前图的框一次性替换：单次撤销快照 + 单次列表刷新 + 单次保存。
        from ...engine.inference_task import merge_boxes, remove_empty_sidecar

        index = self.current_background_index
        merged = merge_boxes(self.detection_boxes, result.boxes,
                             replace_auto=replace_auto,
                             class_filter=self._filter_for_run())
        self.save_undo_state()
        self.detection_boxes = merged
        if index >= 0:
            self.detection_boxes_dict[index] = list(merged)
        canvas = getattr(self, 'canvas', None)
        if canvas is not None:
            canvas.selected_box = None
            canvas.selected_boxes = []
            if hasattr(canvas, 'update_status_label'):
                canvas.update_status_label()
            canvas.update()
        self.update_label_list()
        if index < 0:
            return False
        path = self.background_images[index]
        if not merged and not (getattr(self, 'canvas_items', None) or []):
            # 会产生大量 shapes 为 [] 的空 json。
            #
            #
            if self._sidecar_has_content(path):
                self.save_json(path, os.path.basename(path), "",
                               canvas_items=self.canvas_items, current_index=index)
            remove_empty_sidecar(path)
            self._refresh_background_item_status(index, path)
            return False
        self.save_json(path, os.path.basename(path), "",
                       canvas_items=self.canvas_items, current_index=index)
        return True

    @staticmethod
    def _sidecar_has_content(image_path):
        import json
        import os

        json_path = os.path.splitext(image_path)[0] + ".json"
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict):
            return True
        shapes = data.get("shapes")
        if not isinstance(shapes, list):
            return True
        return bool(shapes)

    def _inference_dataset_changed(self):
        current = tuple(getattr(self, 'background_images', None) or ())
        return current != getattr(self, '_inference_dataset', None)

    # ---------- 配置持久化 ----------

    def _save_inference_settings(self):
        from ...core import config_manager
        detector = getattr(self, '_detector', None)
        row = getattr(self, 'model_row', None)
        if detector is None or row is None:
            return
        width, height = row.input_size()
        config_manager.save_all(inference_settings={
            "model_path": detector.model_path,
            "input_size": (width, height),
            # 任务：手动指定过就记住，下次加载同一模型不用再选一遍
            "task": getattr(detector, "task", "auto"),
            # 没有 ROI 的区域模式。
            "window_spec": dict(getattr(self, '_window_spec', None) or {}),
        })

    def _saved_window_spec(self):
        # 上次用过的窗口参数；没存过则返回空表。
        from ...core import config_manager
        settings = config_manager.load_all().get('inference_settings') or {}
        spec = settings.get("window_spec")
        return dict(spec) if isinstance(spec, dict) else {}

    def _window_spec_for_run(self):
        # 取本次推理要用的窗口参数。
        panel = getattr(self, '_scope_panel', None)
        if panel is not None and getattr(self, '_scope_panel_open', False):
            try:
                spec = panel.window_spec()
            except Exception:
                spec = None
            if spec:
                return dict(spec)
        return self._effective_window_spec()

    def _effective_window_spec(self):
        # 实际要用的窗口参数：本次会话设过的优先，其次配置里存的，最后默认值。
        from ..sliding_window_dialog import (
            DEFAULT_OVERLAP, DEFAULT_WINDOW,
        )

        current = getattr(self, '_window_spec', None)
        if current:
            return dict(current)
        saved = self._saved_window_spec()
        if saved:
            return saved
        from ..widgets.window_params import DEFAULT_DEDUP_CONTAIN
        return {"w": DEFAULT_WINDOW, "h": DEFAULT_WINDOW,
                "overlap": DEFAULT_OVERLAP,
                "overlap_x": DEFAULT_OVERLAP,
                "overlap_y": DEFAULT_OVERLAP,
                "dedup_contain": DEFAULT_DEDUP_CONTAIN}
