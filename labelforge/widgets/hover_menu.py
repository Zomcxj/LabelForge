from PySide6.QtWidgets import QMenu


class HoverKeepMenu(QMenu):
    # 点击菜单项不关闭，鼠标移开后关闭。

    def __init__(self, parent=None, first_action_momentary=True):
        super().__init__(parent)
        self._first_action_momentary = first_action_momentary

    def mouseReleaseEvent(self, event):
        action = self.actionAt(event.pos())
        if action and action.isEnabled():
            if self._first_action_momentary and action == self.actions()[0]:
                action.triggered.emit(False)
                event.accept()
                return
            action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.hide()
