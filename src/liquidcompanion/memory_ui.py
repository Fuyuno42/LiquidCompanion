from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class MemoryDialog(QDialog):
    def __init__(self, memory, parent):
        super().__init__(parent)
        self.memory = memory
        self.setWindowTitle("长期记忆")
        self.resize(510, 360)
        box = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索记忆")
        self.list = QListWidget()
        box.addWidget(self.search)
        box.addWidget(self.list)
        bar = QHBoxLayout()
        box.addLayout(bar)
        for label, fn in (
            ("添加事实", self.add),
            ("编辑", self.edit),
            ("删除", self.remove),
            ("导出", self.export),
        ):
            button = QPushButton(label)
            button.clicked.connect(fn)
            bar.addWidget(button)
        self.search.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        query = self.search.text().casefold()
        self.rows = [
            r for r in self.memory.items() if query in (r["key"] + " " + r["text"]).casefold()
        ]
        self.list.clear()
        for r in self.rows:
            self.list.addItem(
                f"{r['kind']} · {r['key']} · {r['text']} ({r['value']:.2f})"
                + (" [已归档]" if r["archived"] else "")
            )

    def add(self):
        import time

        key, ok = QInputDialog.getText(self, "事实", "名称")
        if ok and key.strip():
            text, ok = QInputDialog.getText(self, "事实", "内容")
            if ok:
                with self.memory.db:
                    self.memory.remember(
                        "semantic", "fact/" + key[:100], text[:500], 0.5, 0.9, time.time()
                    )
                self.refresh()

    def edit(self):
        index = self.list.currentRow()
        if index < 0:
            return
        row = self.rows[index]
        text, ok = QInputDialog.getText(self, "编辑记忆", "内容", text=row["text"])
        if ok:
            value, ok = QInputDialog.getDouble(
                self, "编辑记忆", "偏好或强度", row["value"], 0, 1, 2
            )
            if ok:
                self.memory.edit(row["kind"], row["key"], text, value)
                self.refresh()

    def remove(self):
        index = self.list.currentRow()
        if (
            index >= 0
            and QMessageBox.question(self, "删除记忆", "删除选中记录？") == QMessageBox.Yes
        ):
            row = self.rows[index]
            self.memory.delete(row["kind"], row["key"])
            self.refresh()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出本地记忆", "memories.json", "JSON (*.json)"
        )
        if path:
            self.memory.export(path)
