from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QApplication, QLineEdit


class HoverDismissPopup(QWidget):
    # 鼠标移出后自动收起的轻量弹层。

    def __init__(self, parent=None, flags=None):
        # `flags` 默认值不能直接写 `Qt.Popup`：默认参数在类定义时求值，
        # 而测试桩（`tests/conftest.py` 的假 Qt）只注册了用到的那几个枚举名，
        # 没有 `Popup`，会以 `AttributeError` 让导入就失败。放到函数体里取。
        if flags is None:
            flags = Qt.Popup
        super().__init__(parent, flags)
        # 透明背景：去掉 Qt 为顶层窗口铺设的不透明方形底，QSS 的圆角才能生效。
        self.setAttribute(Qt.WA_TranslucentBackground)
        # 样式背景：裸 QWidget 默认不画 QSS 的 background-color（会变成全透明），
        # 必须显式打开才会让 `QWidget#optionsPopup` 那条规则真的着色。
        self.setAttribute(Qt.WA_StyledBackground, True)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        focus_widget = QApplication.focusWidget()
        if isinstance(focus_widget, QLineEdit) and self.isAncestorOf(focus_widget):
            return
        self.hide()
