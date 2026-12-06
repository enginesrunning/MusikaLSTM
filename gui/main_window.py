from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QVBoxLayout, QWidget

from musika.config import compute_device


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MusikaLSTM")
        self.resize(800, 600)

        tabs = QTabWidget()
        tabs.addTab(self._placeholder("Data preparation will go here."), "Data")
        tabs.addTab(self._placeholder("Training will go here."), "Train")
        tabs.addTab(self._placeholder("Music generation will go here."), "Generate")
        self.setCentralWidget(tabs)

        self.statusBar().showMessage("Ready")
        self.statusBar().addPermanentWidget(QLabel(f"Device: {compute_device()}"))

    def _placeholder(self, text):
        page = QWidget()
        layout = QVBoxLayout(page)
        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        return page