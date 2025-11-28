import os
import sys
import time
import cv2
import numpy as np
from threading import Thread
from PyQt6.QtWidgets import (
    QApplication, QWidget, QFileDialog, QMessageBox
)
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt, QMetaObject, Q_ARG

# 导入你转换后的 UI 文件
from mainWindow import Ui_Form  # 确保 UI 文件名正确
from ultralytics import YOLOv10

# 导入 qt_material
from qt_material import apply_stylesheet

class YOLOv10App(QWidget):
    def __init__(self):
        super().__init__()
        self.ui = Ui_Form()
        self.ui.setupUi(self)

        # 原有变量
        self.model = None
        self.confValue = 0.2  # 默认置信度
        self.fontSize = 2     # 默认字体/线条大小
        self.image_path = None
        # 新增变量：视频/摄像头检测状态
        self.video_path = None
        self.is_video_detecting = False  # 视频检测状态
        self.is_camera_detecting = False  # 摄像头检测状态
        self.video_cap = None  # 视频/摄像头捕获实例

        # 初始化 UI 显示
        self.ui.label_font_value.setText(f"字体大小: {self.fontSize}")
        self.load_models('./weights')
        self.ui.label_conf_value.setText(f"{self.confValue:.2f}")
        self.ui.label_display.setText("请选择图片/视频或开启摄像头")

        # -------------------------- 信号绑定 --------------------------
        self.ui.slider_confidence.valueChanged.connect(self.updateConfValue)
        self.ui.dial_fontSample.valueChanged.connect(self.updateFontsize)
        self.ui.btn_chooseImage.clicked.connect(self.selectImage)
        self.ui.btn_detectImage.clicked.connect(self.detectImage)
        self.ui.btn_chooseVideo.clicked.connect(self.selectVideo)
        self.ui.btn_detectVideo.clicked.connect(self.detectVideo)
        self.ui.btn_stopVideo.clicked.connect(self.stopVideo)
        self.ui.btn_cameraStart.clicked.connect(self.startCamera)
        self.ui.btn_cameraStop.clicked.connect(self.stopCamera)
        # ----------------------------------------------------------------------------------------

    """---------------------------- 原有模型和参数设置 -------------------------------"""
    def load_models(self, directory):
        if not os.path.exists(directory):
            print(f"Directory {directory} does not exist.")
            QMessageBox.warning(self, '目录错误', '未找到待导入的模型的目录')
            return
        model_files = [f for f in os.listdir(directory) if f.endswith('.pt')]
        self.ui.comboBox_model.addItems(model_files)

    def updateConfValue(self, Value):
        self.confValue = Value / 100.0
        self.ui.label_conf_value.setText(f"{self.confValue:.2f}")

    def updateFontsize(self, Value):
        self.fontSize = int(np.interp(Value, [0, 100], [1, 10]))
        self.ui.label_font_value.setText(f"字体大小: {self.fontSize}")

    def getModel(self):
        currModel = self.ui.comboBox_model.currentText()
        if not currModel:
            QMessageBox.warning(self, '模型错误', '未选择检测模型')
            return False
        model_path = os.path.join('./weights', currModel)
        try:
            self.model = YOLOv10(model_path)
            return True
        except Exception as e:
            QMessageBox.critical(self, '模型加载失败', f'无法加载模型：{str(e)}')
            return False

    """---------------------------- 原有图片处理 -------------------------------"""
    def selectImage(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)"
        )
        if file_path:
            print(f"Selected file: {file_path}")
            self.image_path = file_path
            self.display_image(file_path)

    def detectImage(self):
        if self.image_path is None:
            QMessageBox.warning(self, '数据错误', '未导入待检测图片')
            return
        if not self.getModel():
            return
        img = cv2.imread(self.image_path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, '图像错误', '无法加载图像')
            return
        print("开始检测...")
        results = self.model(img, conf=self.confValue)[0]
        annotated_img = results.plot(line_width=self.fontSize, font_size=self.fontSize)
        print("检测完成，更新显示...")
        self.display_frame(annotated_img)

    """---------------------------- 通用显示函数 -------------------------------"""
    def display_image(self, image_path):
        pixmap = QPixmap(image_path)
        self._update_display(pixmap)

    def display_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self._update_display(pixmap)

    def _update_display(self, pixmap):
        if pixmap.isNull():
            return
        scaled_pixmap = pixmap.scaled(
            self.ui.label_display.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        QMetaObject.invokeMethod(
            self.ui.label_display,
            "setPixmap",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(QPixmap, scaled_pixmap)
        )
        self.ui.label_display.setAlignment(Qt.AlignmentFlag.AlignCenter)

    """---------------------------- 视频检测功能 -------------------------------"""
    def selectVideo(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "", "Videos (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            print(f"Selected video: {file_path}")
            self.video_path = file_path
            self._show_video_preview()

    def _show_video_preview(self):
        cap = cv2.VideoCapture(self.video_path)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                self.display_frame(frame)
            cap.release()

    def detectVideo(self):
        if self.video_path is None:
            QMessageBox.warning(self, '数据错误', '未选择待检测视频')
            return
        if not self.getModel():
            return
        if self.is_video_detecting:
            QMessageBox.information(self, '提示', '正在检测中，请勿重复点击')
            return

        self.is_video_detecting = True
        self.ui.btn_detectVideo.setEnabled(False)
        self.ui.btn_stopVideo.setEnabled(True)
        video_thread = Thread(target=self._video_detect_loop, daemon=True)
        video_thread.start()

    def _video_detect_loop(self):
        self.video_cap = cv2.VideoCapture(self.video_path)
        if not self.video_cap.isOpened():
            QMessageBox.warning(self, '视频错误', '无法打开视频文件')
            self.reset_video_state()
            return

        fps = self.video_cap.get(cv2.CAP_PROP_FPS) or 30
        delay = 1 / fps

        while self.is_video_detecting:
            ret, frame = self.video_cap.read()
            if not ret:
                break

            results = self.model(frame, conf=self.confValue, imgsz=416)[0]
            annotated_frame = results.plot(line_width=self.fontSize, font_size=self.fontSize)
            self.display_frame(annotated_frame)
            time.sleep(delay)

        self.reset_video_state()

    def stopVideo(self):
        self.is_video_detecting = False
        self.reset_video_state()

    def reset_video_state(self):
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        self.is_video_detecting = False
        QMetaObject.invokeMethod(self.ui.btn_detectVideo, "setEnabled", Qt.ConnectionType.QueuedConnection, Q_ARG(bool, True))
        QMetaObject.invokeMethod(self.ui.btn_stopVideo, "setEnabled", Qt.ConnectionType.QueuedConnection, Q_ARG(bool, False))

    """---------------------------- 摄像头检测功能 (已修复和优化) -------------------------------"""
    def startCamera(self):
        if not self.getModel():
            return
        if self.is_camera_detecting:
            QMessageBox.information(self, '提示', '摄像头已在检测中')
            return

        # 确保之前的资源被释放
        if self.video_cap:
            self.video_cap.release()

        self.is_camera_detecting = True
        self.ui.btn_cameraStart.setEnabled(False)
        self.ui.btn_cameraStop.setEnabled(True)
        camera_thread = Thread(target=self._camera_detect_loop, daemon=True)
        camera_thread.start()

    def _camera_detect_loop(self):
        # 关键修复：使用 CAP_DSHOW 后端以提高Windows兼容性
        self.video_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.video_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.video_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.video_cap.isOpened():
            QMessageBox.warning(self, '摄像头错误', '无法打开摄像头，请检查是否被其他程序占用。')
            self.reset_camera_state()
            return

        # 优化：设置缓冲区大小为1，减少延迟
        self.video_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while self.is_camera_detecting:
            ret, frame = self.video_cap.read()
            if not ret:
                print("[警告] 摄像头帧读取失败。")
                break

            results = self.model(frame, conf=self.confValue, imgsz=416)[0]
            annotated_frame = results.plot(line_width=self.fontSize, font_size=self.fontSize)
            self.display_frame(annotated_frame)

        self.reset_camera_state()

    def stopCamera(self):
        self.is_camera_detecting = False
        self.reset_camera_state()

    def reset_camera_state(self):
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        self.is_camera_detecting = False
        # 关键修复：使用 Q_ARG 正确传递参数
        QMetaObject.invokeMethod(self.ui.btn_cameraStart, "setEnabled", Qt.ConnectionType.QueuedConnection, Q_ARG(bool, True))
        QMetaObject.invokeMethod(self.ui.btn_cameraStop, "setEnabled", Qt.ConnectionType.QueuedConnection, Q_ARG(bool, False))
        QMetaObject.invokeMethod(self.ui.label_display, "setText", Qt.ConnectionType.QueuedConnection, Q_ARG(str, "请选择图片/视频或开启摄像头"))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    apply_stylesheet(app, theme="light_blue.xml")
    ex = YOLOv10App()
    ex.setWindowTitle("YOLOv10 手语检测（支持图片/视频/摄像头）")
    ex.show()
    sys.exit(app.exec())