"""
TGAM 任务三：实时脑波频段可视化面板 (GUI Viewer)

使用 PyQt5 + pyqtgraph 实现高性能实时数据可视化。

功能模块：
    1. 主图表：8 个频段的能量柱状图（对数归一化）
    2. 次图表：Intention Score 与 Baseline 折线图
    3. 控制面板：串口选择、连接、参数调节

设计原则：
    - 高性能实时刷新（使用 pyqtgraph）
    - 清晰的 UI 布局（Qt Layouts）
    - 线程安全的数据通信（QThread）
"""

import sys
import numpy as np
from collections import deque
from typing import Optional

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSlider, QGroupBox, QSpinBox,
    QDoubleSpinBox, QMessageBox, QStatusBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont

import pyqtgraph as pg

# Import Task 1 and Task 2 modules
from task1_integrated import TGAMParser, SerialDataSource, FileDataSource
from task2_intention_detector import IntentionDetector


# ============================================================================
# Part 1: Data Acquisition Thread (避免 GUI 阻塞)
# ============================================================================

class DataAcquisitionThread(QThread):
    """
    数据采集线程

    在后台线程中读取串口/文件数据，避免阻塞 GUI 主线程
    """

    # 信号定义（线程安全通信）
    eeg_data_received = pyqtSignal(dict)  # EEG Power 数据
    poor_signal_detected = pyqtSignal(int)  # 信号质量异常
    connection_error = pyqtSignal(str)  # 连接错误

    def __init__(self, data_source):
        super().__init__()
        self.data_source = data_source
        self.parser = TGAMParser()
        self.running = False

        # 注册回调
        self.parser.set_eeg_power_callback(self._on_eeg_power)
        self.parser.set_poor_signal_callback(self._on_poor_signal)

    def _on_eeg_power(self, data: dict):
        """EEG Power 数据回调（在工作线程中）"""
        # 通过信号发送到主线程
        self.eeg_data_received.emit(data)

    def _on_poor_signal(self, value: int):
        """信号质量异常回调"""
        self.poor_signal_detected.emit(value)

    def run(self):
        """线程主循环"""
        try:
            if not self.data_source.open():
                # 尝试获取详细错误信息
                error_detail = getattr(self.data_source, 'last_error', 'Failed to open data source')
                self.connection_error.emit(error_detail)
                return

            self.running = True

            # 判断数据源类型
            from task1_integrated import FileDataSource
            is_file_mode = isinstance(self.data_source, FileDataSource)

            while self.running:
                byte_val = self.data_source.read_byte()
                if byte_val is not None:
                    self.parser.parse_byte(byte_val)
                else:
                    # 文件模式：检查是否读取完毕
                    if is_file_mode and not self.data_source.is_available():
                        break
                    # 串口模式：继续等待数据
                    self.msleep(10)

        except Exception as e:
            self.connection_error.emit(f"Error: {str(e)}")

        finally:
            self.data_source.close()
            self.running = False

    def stop(self):
        """停止线程"""
        self.running = False


# ============================================================================
# Part 2: Main GUI Window
# ============================================================================

class EEGVisualizerWindow(QMainWindow):
    """
    EEG 可视化主窗口
    """

    def __init__(self):
        super().__init__()

        # 数据成员
        self.data_thread: Optional[DataAcquisitionThread] = None
        self.detector: Optional[IntentionDetector] = None
        self.is_connected = False

        # 数据历史记录（用于绘图）
        self.max_history = 300  # 最多保存 300 个数据点（约 5 分钟）
        self.score_history = deque(maxlen=self.max_history)
        self.baseline_history = deque(maxlen=self.max_history)
        self.time_axis = deque(maxlen=self.max_history)
        self.time_counter = 0

        # 当前 EEG 频段数据（用于柱状图）
        self.current_eeg_bands = [0] * 8
        self.band_names = ['Delta', 'Theta', 'L-Alpha', 'H-Alpha',
                          'L-Beta', 'H-Beta', 'L-Gamma', 'M-Gamma']

        # 统计信息
        self.packet_count = 0
        self.trigger_count = 0

        # 初始化 UI
        self.init_ui()

        # 启动定时器（检查串口列表更新）
        self.port_refresh_timer = QTimer()
        self.port_refresh_timer.timeout.connect(self.refresh_serial_ports)
        self.port_refresh_timer.start(2000)  # 每 2 秒刷新一次

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("TGAM EEG Visualizer - Intention Detection")
        self.setGeometry(100, 100, 1400, 900)

        # 设置深色主题
        pg.setConfigOption('background', (30, 30, 30))
        pg.setConfigOption('foreground', 'w')

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局（垂直）
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # 添加控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)

        # 添加图表区域
        charts_widget = self.create_charts_area()
        main_layout.addWidget(charts_widget, stretch=1)

        # 添加状态栏
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Ready. Please connect to start monitoring.")

    def create_control_panel(self) -> QGroupBox:
        """创建控制面板"""
        group_box = QGroupBox("Control Panel")
        layout = QHBoxLayout()

        # === 连接控制区 ===
        connection_layout = QVBoxLayout()

        # 串口选择
        port_layout = QHBoxLayout()
        port_layout.addWidget(QLabel("Serial Port:"))
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(150)
        self.refresh_serial_ports()
        port_layout.addWidget(self.port_combo)

        self.refresh_port_btn = QPushButton("🔄")
        self.refresh_port_btn.setMaximumWidth(40)
        self.refresh_port_btn.clicked.connect(self.refresh_serial_ports)
        port_layout.addWidget(self.refresh_port_btn)

        connection_layout.addLayout(port_layout)

        # 波特率选择
        baudrate_layout = QHBoxLayout()
        baudrate_layout.addWidget(QLabel("Baudrate:"))
        self.baudrate_combo = QComboBox()
        self.baudrate_combo.addItems(["9600", "57600", "115200"])
        self.baudrate_combo.setCurrentText("57600")  # 默认 57600
        self.baudrate_combo.setMinimumWidth(100)
        baudrate_layout.addWidget(self.baudrate_combo)
        connection_layout.addLayout(baudrate_layout)

        # 连接按钮
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px; }")
        self.connect_btn.clicked.connect(self.toggle_connection)
        connection_layout.addWidget(self.connect_btn)

        layout.addLayout(connection_layout)

        # 分隔线
        layout.addWidget(self.create_vertical_separator())

        # === 算法参数调节区 ===
        params_layout = QVBoxLayout()
        params_layout.addWidget(QLabel("Algorithm Parameters:"))

        # Baseline Window
        baseline_layout = QHBoxLayout()
        baseline_layout.addWidget(QLabel("Baseline Window (s):"))
        self.baseline_spin = QSpinBox()
        self.baseline_spin.setRange(3, 30)
        self.baseline_spin.setValue(10)
        self.baseline_spin.valueChanged.connect(self.update_detector_params)
        baseline_layout.addWidget(self.baseline_spin)
        params_layout.addLayout(baseline_layout)

        # Trigger Threshold
        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel("Trigger Threshold (x):"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(1.1, 3.0)
        self.threshold_spin.setSingleStep(0.1)
        self.threshold_spin.setValue(1.5)
        self.threshold_spin.valueChanged.connect(self.update_detector_params)
        threshold_layout.addWidget(self.threshold_spin)
        params_layout.addLayout(threshold_layout)

        # Trigger Duration
        duration_layout = QHBoxLayout()
        duration_layout.addWidget(QLabel("Trigger Duration (s):"))
        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(1, 10)
        self.duration_spin.setValue(2)
        self.duration_spin.valueChanged.connect(self.update_detector_params)
        duration_layout.addWidget(self.duration_spin)
        params_layout.addLayout(duration_layout)

        layout.addLayout(params_layout)

        # 分隔线
        layout.addWidget(self.create_vertical_separator())

        # === 统计信息区 ===
        stats_layout = QVBoxLayout()
        stats_layout.addWidget(QLabel("Statistics:"))

        self.packets_label = QLabel("Packets: 0")
        self.packets_label.setFont(QFont("Arial", 10, QFont.Bold))
        stats_layout.addWidget(self.packets_label)

        self.triggers_label = QLabel("Triggers: 0")
        self.triggers_label.setFont(QFont("Arial", 10, QFont.Bold))
        self.triggers_label.setStyleSheet("color: #FF9800;")
        stats_layout.addWidget(self.triggers_label)

        self.signal_label = QLabel("Signal: --")
        stats_layout.addWidget(self.signal_label)

        layout.addLayout(stats_layout)

        group_box.setLayout(layout)
        return group_box

    def create_vertical_separator(self) -> QWidget:
        """创建垂直分隔线"""
        separator = QWidget()
        separator.setFixedWidth(2)
        separator.setStyleSheet("background-color: #555;")
        return separator

    def create_charts_area(self) -> QWidget:
        """创建图表区域"""
        widget = QWidget()
        layout = QVBoxLayout()

        # === 主图表：EEG 频段能量柱状图 ===
        self.band_chart = pg.PlotWidget(title="EEG Band Power Distribution")
        self.band_chart.setLabel('left', 'Power (log scale)')
        self.band_chart.setLabel('bottom', 'Frequency Bands')
        self.band_chart.showGrid(x=False, y=True, alpha=0.3)

        # 创建柱状图
        x = np.arange(8)
        self.bar_graph = pg.BarGraphItem(x=x, height=[0]*8, width=0.6, brush='c')
        self.band_chart.addItem(self.bar_graph)

        # 设置 X 轴标签
        x_dict = dict(enumerate(self.band_names))
        x_axis = self.band_chart.getAxis('bottom')
        x_axis.setTicks([x_dict.items()])

        layout.addWidget(self.band_chart)

        # === 次图表：Intention Score 与 Baseline 折线图 ===
        self.score_chart = pg.PlotWidget(title="Intention Score vs Baseline")
        self.score_chart.setLabel('left', 'Score')
        self.score_chart.setLabel('bottom', 'Time (seconds)')
        self.score_chart.showGrid(x=True, y=True, alpha=0.3)
        self.score_chart.addLegend()

        # 创建折线
        self.score_line = self.score_chart.plot([], [], pen=pg.mkPen('y', width=2), name='Intention Score')
        self.baseline_line = self.score_chart.plot([], [], pen=pg.mkPen('g', width=2), name='Baseline')

        # 添加触发阈值线（动态更新）
        self.threshold_line = pg.InfiniteLine(
            pos=0, angle=0, pen=pg.mkPen('r', width=1, style=Qt.DashLine),
            label='Threshold', labelOpts={'color': 'r', 'position': 0.95}
        )
        self.score_chart.addItem(self.threshold_line)

        layout.addWidget(self.score_chart)

        widget.setLayout(layout)
        return widget

    def refresh_serial_ports(self):
        """刷新串口列表"""
        try:
            import serial.tools.list_ports
            ports = serial.tools.list_ports.comports()

            current_text = self.port_combo.currentText()
            self.port_combo.clear()

            if ports:
                for port in ports:
                    self.port_combo.addItem(f"{port.device} - {port.description}", port.device)

                # 尝试恢复之前的选择
                index = self.port_combo.findText(current_text)
                if index >= 0:
                    self.port_combo.setCurrentIndex(index)
            else:
                self.port_combo.addItem("No ports available", None)

        except ImportError:
            self.port_combo.clear()
            self.port_combo.addItem("pyserial not installed", None)

    def toggle_connection(self):
        """切换连接状态"""
        if not self.is_connected:
            self.start_monitoring()
        else:
            self.stop_monitoring()

    def start_monitoring(self):
        """开始监控"""
        # 获取选择的串口
        port_data = self.port_combo.currentData()
        if port_data is None:
            QMessageBox.warning(self, "Error", "Please select a valid serial port")
            return

        # 获取选择的波特率
        baudrate = int(self.baudrate_combo.currentText())

        # 创建数据源（串口模式）
        data_source = SerialDataSource(port_data, baudrate=baudrate)

        # 创建意图检测器
        self.detector = IntentionDetector(
            baseline_window=self.baseline_spin.value(),
            trigger_threshold=self.threshold_spin.value(),
            trigger_duration=self.duration_spin.value()
        )
        self.detector.set_intention_callback(self.on_intention_detected)
        self.detector.set_score_update_callback(self.on_score_updated)

        # 创建数据采集线程
        self.data_thread = DataAcquisitionThread(data_source)
        self.data_thread.eeg_data_received.connect(self.on_eeg_data_received)
        self.data_thread.poor_signal_detected.connect(self.on_poor_signal)
        self.data_thread.connection_error.connect(self.on_connection_error)
        self.data_thread.start()

        # 更新 UI 状态
        self.is_connected = True
        self.connect_btn.setText("Disconnect")
        self.connect_btn.setStyleSheet("QPushButton { background-color: #F44336; color: white; font-weight: bold; padding: 8px; }")
        self.port_combo.setEnabled(False)
        self.baudrate_combo.setEnabled(False)
        self.statusBar.showMessage(f"Connected to {port_data} @ {baudrate} bps")

        # 重置统计
        self.packet_count = 0
        self.trigger_count = 0
        self.time_counter = 0

    def stop_monitoring(self):
        """停止监控"""
        if self.data_thread:
            self.data_thread.stop()
            self.data_thread.wait()
            self.data_thread = None

        # 更新 UI 状态
        self.is_connected = False
        self.connect_btn.setText("Connect")
        self.connect_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px; }")
        self.port_combo.setEnabled(True)
        self.baudrate_combo.setEnabled(True)
        self.statusBar.showMessage("Disconnected")
        self.statusBar.showMessage("Disconnected")

    def update_detector_params(self):
        """更新检测器参数（实时调整）"""
        if self.detector:
            self.detector.baseline_window = self.baseline_spin.value()
            self.detector.trigger_threshold = self.threshold_spin.value()
            self.detector.trigger_duration = self.duration_spin.value()

            # 调整历史队列大小
            new_maxlen = self.baseline_spin.value()
            if new_maxlen != self.detector.score_history.maxlen:
                # 重新创建队列（保留数据）
                old_data = list(self.detector.score_history)
                self.detector.score_history = deque(old_data[-new_maxlen:], maxlen=new_maxlen)

    def on_eeg_data_received(self, data: dict):
        """接收 EEG 数据（在主线程中）"""
        self.packet_count += 1
        self.packets_label.setText(f"Packets: {self.packet_count}")

        # 调试输出
        if self.packet_count <= 3:
            print(f"[GUI] Packet #{self.packet_count} received - Delta: {data['delta']}, Signal: {data['signal_quality']}")

        # 更新信号质量
        signal_quality = data['signal_quality']
        if signal_quality == 0:
            self.signal_label.setText("Signal: ✓ Good")
            self.signal_label.setStyleSheet("color: #4CAF50;")
        elif signal_quality < 50:
            self.signal_label.setText(f"Signal: ~ Medium ({signal_quality})")
            self.signal_label.setStyleSheet("color: #FFC107;")
        else:
            self.signal_label.setText(f"Signal: ✗ Poor ({signal_quality})")
            self.signal_label.setStyleSheet("color: #F44336;")

        # 更新柱状图（EEG 频段）
        self.current_eeg_bands = [
            data['delta'], data['theta'],
            data['low_alpha'], data['high_alpha'],
            data['low_beta'], data['high_beta'],
            data['low_gamma'], data['mid_gamma']
        ]
        self.update_band_chart()

        # 转发到意图检测器
        if self.detector:
            self.detector.process_eeg_power(data)

    def on_score_updated(self, score: float, baseline: float, trigger_counter: int):
        """得分更新回调"""
        # 添加到历史记录
        self.score_history.append(score)
        self.baseline_history.append(baseline)
        self.time_axis.append(self.time_counter)
        self.time_counter += 1

        # 更新折线图
        self.update_score_chart()

        # 更新触发阈值线
        if baseline > 0:
            threshold_value = baseline * self.threshold_spin.value()
            self.threshold_line.setValue(threshold_value)

    def on_intention_detected(self, score: float, baseline: float, context: dict):
        """意念触发回调"""
        self.trigger_count += 1
        self.triggers_label.setText(f"Triggers: {self.trigger_count}")

        # 状态栏闪烁提示
        self.statusBar.showMessage(
            f"*** INTENTION DETECTED #{self.trigger_count} *** "
            f"Score={score:.3f}, Baseline={baseline:.3f}, Ratio={score/baseline:.2f}x",
            5000  # 显示 5 秒
        )

        # TODO: Task 4 将在此处触发相机拍照
        print(f"[GUI] Intention detected! Trigger #{self.trigger_count}")

    def on_poor_signal(self, value: int):
        """信号质量异常"""
        self.statusBar.showMessage(f"Warning: Poor signal quality (0x{value:02X})", 3000)

    def on_connection_error(self, error_msg: str):
        """连接错误"""
        QMessageBox.critical(self, "Connection Error", error_msg)
        self.stop_monitoring()

    def update_band_chart(self):
        """更新频段柱状图"""
        # 对数归一化（避免 Delta 能量过大）
        bands_array = np.array(self.current_eeg_bands, dtype=float)
        bands_array[bands_array == 0] = 1  # 避免 log(0)

        # 取对数
        log_bands = np.log10(bands_array)

        # 更新柱状图
        self.bar_graph.setOpts(height=log_bands)

    def update_score_chart(self):
        """更新得分折线图"""
        if len(self.score_history) > 0:
            time_array = np.array(self.time_axis)
            score_array = np.array(self.score_history)
            baseline_array = np.array(self.baseline_history)

            self.score_line.setData(time_array, score_array)
            self.baseline_line.setData(time_array, baseline_array)

    def closeEvent(self, event):
        """窗口关闭事件"""
        if self.is_connected:
            self.stop_monitoring()
        event.accept()


# ============================================================================
# Part 3: File Mode Viewer (用于离线数据分析)
# ============================================================================

class FileViewer(EEGVisualizerWindow):
    """
    文件模式查看器（继承主窗口）
    用于离线分析历史数据
    """

    def __init__(self, file_path: str, speed_factor: float = 1.0):
        self.file_path = file_path
        self.speed_factor = speed_factor
        super().__init__()

        # 修改标题
        self.setWindowTitle(f"TGAM EEG Visualizer - File Mode: {file_path}")

        # 隐藏串口选择
        self.port_combo.hide()
        self.refresh_port_btn.hide()
        self.baudrate_combo.hide()

        # 自动开始播放
        self.connect_btn.setText("Start Playback")
        QTimer.singleShot(500, self.start_monitoring)

    def start_monitoring(self):
        """开始播放文件"""
        # 创建文件数据源
        data_source = FileDataSource(self.file_path, self.speed_factor)

        # 创建意图检测器
        self.detector = IntentionDetector(
            baseline_window=self.baseline_spin.value(),
            trigger_threshold=self.threshold_spin.value(),
            trigger_duration=self.duration_spin.value()
        )
        self.detector.set_intention_callback(self.on_intention_detected)
        self.detector.set_score_update_callback(self.on_score_updated)

        # 创建数据采集线程
        self.data_thread = DataAcquisitionThread(data_source)
        self.data_thread.eeg_data_received.connect(self.on_eeg_data_received)
        self.data_thread.poor_signal_detected.connect(self.on_poor_signal)
        self.data_thread.connection_error.connect(self.on_connection_error)
        self.data_thread.finished.connect(self.on_playback_finished)
        self.data_thread.start()

        # 更新 UI 状态
        self.is_connected = True
        self.connect_btn.setText("Stop Playback")
        self.connect_btn.setStyleSheet("QPushButton { background-color: #F44336; color: white; font-weight: bold; padding: 8px; }")
        self.statusBar.showMessage(f"Playing: {self.file_path} (Speed: {self.speed_factor}x)")

    def on_playback_finished(self):
        """播放完成"""
        self.statusBar.showMessage("Playback finished", 5000)
        self.stop_monitoring()


# ============================================================================
# Part 4: Main Entry Point
# ============================================================================

def main():
    """主程序入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="TGAM Task 3 - Real-time EEG Visualization GUI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage Examples:

  Serial Mode (Real-time):
    python task3_gui_viewer.py

  File Mode (Offline Analysis):
    python task3_gui_viewer.py --file ../Data/Rawdata.txt
    python task3_gui_viewer.py --file ../Data/Rawdata.txt --speed 5.0
        """
    )

    parser.add_argument(
        '--file',
        help='Data file path for offline analysis'
    )

    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='Playback speed factor (file mode only, default: 1.0)'
    )

    args = parser.parse_args()

    # 创建应用
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # 使用 Fusion 风格

    # 根据模式创建窗口
    if args.file:
        window = FileViewer(args.file, args.speed)
    else:
        window = EEGVisualizerWindow()

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
