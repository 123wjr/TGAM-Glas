# TGAM 意念拍照系统 - 使用指南

基于 NeuroSky TGAM 脑电模块的意念控制拍照系统。通过分析 Alpha 和 Beta 波的能量比值，识别用户的专注意图，触发相机拍照。

---

## 快速开始

### 1. 安装依赖

```bash
pip install PyQt5 pyqtgraph numpy pyserial
# 或使用清华镜像源（国内推荐）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple PyQt5 pyqtgraph numpy pyserial
```

### 2. 连接设备

1. 将 TGAM 设备通过 USB 连接到电脑
2. 查看设备管理器，确认串口号（例如 COM6）
3. 确认设备波特率（通常为 9600 或 57600）

### 3. 启动 GUI

```bash
python task3_gui_viewer.py
```

### 4. 配置连接

在 GUI 界面上：
- **Serial Port**: 选择正确的串口（如 COM6）
- **Baudrate**: 选择波特率（57600 或 9600）
- 点击 **Connect** 按钮

### 5. 观察数据

**柱状图**（上方）- 显示 8 个频段的实时能量：
- Delta (0.5-2.75Hz)
- Theta (3.5-6.75Hz)
- Low Alpha (7.5-9.25Hz)
- High Alpha (10-11.75Hz)
- Low Beta (13-16.75Hz)
- High Beta (18-29.75Hz)
- Low Gamma (31-39.75Hz)
- Middle Gamma (41-49.75Hz)

**折线图**（下方）- 显示意图得分：
- 黄色线：Intention Score（当前意图得分）
- 绿色线：Baseline（动态基线）
- 红色虚线：Trigger Threshold（触发阈值）

---

## 核心算法

### 意图得分计算

```
Intention_Score = (Low_Beta + High_Beta) / (Low_Alpha + High_Alpha)
```

### 触发条件

当 `Intention_Score > Baseline × 1.5` 且持续 2 秒时，触发意念事件。

### 动态基线

使用过去 10 秒的移动平均作为基线，自适应个体差异。

---

## 参数调节

### Baseline Window（基线窗口）
- **默认**: 10 秒
- **范围**: 3-30 秒
- **说明**: 计算动态基线的时间窗口，越大越稳定但响应越慢

### Trigger Threshold（触发阈值）
- **默认**: 1.5x
- **范围**: 1.1-3.0x
- **说明**: 得分需超过基线的倍数，越小越容易触发

### Trigger Duration（持续时间）
- **默认**: 2 秒
- **范围**: 1-10 秒
- **说明**: 需维持高得分的时间，越短越敏感

---

## 文件结构

```
TGAM/
├── Code/
│   ├── task1_integrated.py          # TGAM 协议解析器
│   ├── task2_intention_detector.py  # 意图检测算法
│   ├── task3_gui_viewer.py          # GUI 可视化界面
│   ├── requirements_gui.txt         # 依赖库列表
│   ├── README.md                    # 本文档
│   ├── CHANGELOG.md                 # 版本更新记录
│   └── Photo_plan.md                # 项目规划文档
└── Data/
    └── Rawdata.txt                  # 测试数据（可选）
```

---

## 使用模式

### 模式 1: 串口实时监控（需要硬件）

```bash
python task3_gui_viewer.py
```

在界面上选择串口和波特率，点击 Connect。

### 模式 2: 文件离线分析（测试用）

```bash
python task3_gui_viewer.py --file ../Data/Rawdata.txt --speed 5.0
```

从历史数据文件读取，加速播放（5倍速）。

---

## 常见问题

### Q1: 连接后柱状图不更新

**检查**：
1. 串口是否被其他程序占用（关闭串口助手）
2. 波特率是否正确（尝试 9600 或 57600）
3. 信号质量是否过差（调整头戴位置）

### Q2: 信号质量显示 "Poor"

**解决**：
1. 调整头戴位置，确保金属触点接触皮肤
2. 清洁触点（酒精棉）
3. 等待 10-20 秒让设备稳定

### Q3: 从不触发意念事件

**调整参数**：
1. 降低 Trigger Threshold（从 1.5 降到 1.3）
2. 减少 Trigger Duration（从 2 降到 1）
3. 观察折线图，确认 Score 有明显波动

### Q4: 数据更新很慢

**正常现象**：
- TGAM 设备输出频率约 0.5-1 包/秒
- 柱状图每 1-2 秒更新一次
- 累积 20-30 秒后图表变化更明显

---

## 技术规格

### 数据流程

```
[TGAM 设备] --(串口)--> [Parser] --> [Detector] --> [GUI]
                                            |
                                            v
                                    [意念触发事件]
                                            |
                                            v
                                   [相机拍照 - Task 4]
```

### 性能指标

- **解析速率**: 9600/57600 bps
- **刷新率**: 0.5-1 Hz（每秒 0.5-1 个数据包）
- **触发延迟**: 2-3 秒（取决于 Duration 参数）
- **内存占用**: < 100 MB
- **CPU 占用**: < 10%

---

## 代码导入示例

### 基础使用

```python
from task1_integrated import SerialDataSource, TGAMParser
from task2_intention_detector import IntentionDetector

# 创建数据源
data_source = SerialDataSource("COM6", baudrate=57600)

# 创建解析器
parser = TGAMParser()

# 创建检测器
detector = IntentionDetector(
    baseline_window=10,
    trigger_threshold=1.5,
    trigger_duration=2
)

# 注册回调
def on_intention_detected(score, baseline, context):
    print(f"意念触发！得分={score:.2f}, 基线={baseline:.2f}")

detector.set_intention_callback(on_intention_detected)

# 数据处理链
parser.set_eeg_power_callback(lambda data: detector.process_eeg_power(data))

# 主循环
data_source.open()
while True:
    byte_val = data_source.read_byte()
    if byte_val is not None:
        parser.parse_byte(byte_val)
```

---

## 项目状态

- ✅ **Task 1**: TGAM 协议解析器 - 已完成
- ✅ **Task 2**: 意图特征提取算法 - 已完成
- ✅ **Task 3**: 实时可视化 GUI - 已完成
- ⏳ **Task 4**: 相机联动拍照 - 计划中

---

## 开发计划

### 短期（Task 4）
- [ ] 集成 OpenCV 相机控制
- [ ] 意念触发时自动拍照
- [ ] 照片预览和保存
- [ ] GUI 拍照提示

### 长期
- [ ] 嵌入式平台移植（STM32）
- [ ] 蓝牙无线通信
- [ ] 手机 App 开发
- [ ] 多模式触发（眨眼、咬牙等）

---

## 技术支持

### 项目文档
- `Photo_plan.md` - 详细项目规划
- `CHANGELOG.md` - 版本更新历史

### 问题反馈
如遇到问题，请检查：
1. 依赖是否完整安装
2. 串口连接是否正常
3. 设备波特率是否匹配
4. 信号质量是否良好

---

## 许可协议

本项目仅供学习和研究使用。

---

**最后更新**: 2026-03-11
**版本**: v1.0.0
**作者**: TGAM Project Team
