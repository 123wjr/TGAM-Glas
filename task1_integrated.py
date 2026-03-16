"""
TGAM 任务一集成脚本
整合串口状态机与频段数据解析，支持两种运行模式

模式 1: 串口实时读取模式 (Serial Mode)
    - 直接从串口读取 TGAM 脑电模块的实时数据
    - 适用于硬件连接调试和实时监控

模式 2: 文件模拟读取模式 (File Mode)
    - 从 Rawdata.txt 读取历史数据进行离线分析
    - 适用于算法验证和数据回放

设计原则：
    - C-style 友好的架构，便于移植到嵌入式平台
    - 清晰的分层设计：Parser 层、HAL 层、App 层
    - 事件驱动机制，支持回调函数
"""

from enum import IntEnum
from typing import Optional, Dict, Callable
import argparse
import sys
import time


# ============================================================================
# Part 1: TGAM 协议解析器 (Parser Layer)
# ============================================================================

class ParserState(IntEnum):
    """状态机状态定义（模拟 C 枚举）"""
    SYNC1 = 0           # 等待第一个同步字节 0xAA
    SYNC2 = 1           # 等待第二个同步字节 0xAA
    LENGTH = 2          # 读取 Payload 长度
    PAYLOAD = 3         # 读取 Payload 数据
    CHECKSUM = 4        # 校验和验证


class DataCode(IntEnum):
    """TGAM 数据代码定义"""
    SIGNAL_QUALITY = 0x02      # 信号质量
    ATTENTION = 0x04           # 专注度
    MEDITATION = 0x05          # 放松度
    EEG_POWER = 0x83           # EEG 频段能量（8个频段 × 3字节）


class EEGBand(IntEnum):
    """EEG 频段索引（8个频段）"""
    DELTA = 0           # Delta 波 (0.5-2.75Hz)
    THETA = 1           # Theta 波 (3.5-6.75Hz)
    LOW_ALPHA = 2       # Low Alpha (7.5-9.25Hz)
    HIGH_ALPHA = 3      # High Alpha (10-11.75Hz)
    LOW_BETA = 4        # Low Beta (13-16.75Hz)
    HIGH_BETA = 5       # High Beta (18-29.75Hz)
    LOW_GAMMA = 6       # Low Gamma (31-39.75Hz)
    MID_GAMMA = 7       # Middle Gamma (41-49.75Hz)


class TGAMParser:
    """
    TGAM 协议解析器

    采用状态机架构，逐字节解析串口数据流。
    设计遵循 C-style 编程范式，便于未来移植到嵌入式平台。
    """

    # 信号质量异常值定义（表示头戴未佩戴好）
    POOR_SIGNAL_VALUES = {0x1D, 0x36, 0x37, 0x38, 0x50, 0x51, 0x52, 0x6B, 0xC8}

    # 协议常量
    SYNC_BYTE = 0xAA
    EEG_POWER_LENGTH = 24    # 8 频段 × 3 字节
    MAX_PAYLOAD_LENGTH = 169  # TGAM 协议最大 Payload 长度

    def __init__(self):
        """初始化解析器状态"""
        self._state = ParserState.SYNC1
        self._payload_length = 0
        self._payload_buffer = bytearray()  # 预分配缓冲区（模拟嵌入式环境）
        self._checksum = 0

        # 解析结果存储
        self._signal_quality = 200  # 初始值 200 表示无信号
        self._attention = 0
        self._meditation = 0
        self._eeg_power = [0] * 8  # 8 个频段的能量值

        # 回调函数（事件驱动）
        self._on_eeg_power_received: Optional[Callable] = None
        self._on_poor_signal: Optional[Callable] = None

    def set_eeg_power_callback(self, callback: Callable[[Dict[str, int]], None]):
        """设置 EEG Power 数据接收回调"""
        self._on_eeg_power_received = callback

    def set_poor_signal_callback(self, callback: Callable[[int], None]):
        """设置信号质量异常回调"""
        self._on_poor_signal = callback

    def parse_byte(self, byte_val: int) -> None:
        """
        逐字节解析状态机（核心方法）

        Args:
            byte_val: 输入字节 (0-255)
        """
        if self._state == ParserState.SYNC1:
            self._handle_sync1(byte_val)
        elif self._state == ParserState.SYNC2:
            self._handle_sync2(byte_val)
        elif self._state == ParserState.LENGTH:
            self._handle_length(byte_val)
        elif self._state == ParserState.PAYLOAD:
            self._handle_payload(byte_val)
        elif self._state == ParserState.CHECKSUM:
            self._handle_checksum(byte_val)

    def _handle_sync1(self, byte_val: int) -> None:
        """处理第一个同步字节"""
        if byte_val == self.SYNC_BYTE:
            self._state = ParserState.SYNC2

    def _handle_sync2(self, byte_val: int) -> None:
        """处理第二个同步字节"""
        if byte_val == self.SYNC_BYTE:
            self._state = ParserState.LENGTH
        else:
            self._state = ParserState.SYNC1

    def _handle_length(self, byte_val: int) -> None:
        """处理 Payload 长度字节"""
        if byte_val > self.MAX_PAYLOAD_LENGTH:
            # 非法长度，重置状态机
            self._reset_state_machine()
            return

        self._payload_length = byte_val
        self._payload_buffer.clear()
        self._checksum = 0
        self._state = ParserState.PAYLOAD

    def _handle_payload(self, byte_val: int) -> None:
        """处理 Payload 数据"""
        self._payload_buffer.append(byte_val)
        self._checksum += byte_val

        if len(self._payload_buffer) >= self._payload_length:
            # Payload 接收完毕，等待校验和
            self._state = ParserState.CHECKSUM

    def _handle_checksum(self, byte_val: int) -> None:
        """处理校验和验证"""
        # 校验和计算：取 checksum 低 8 位取反
        calculated_checksum = (~self._checksum) & 0xFF

        if calculated_checksum == byte_val:
            # 校验通过，解析 Payload
            self._parse_payload()

        # 重置状态机，等待下一帧
        self._reset_state_machine()

    def _reset_state_machine(self) -> None:
        """重置状态机到初始状态"""
        self._state = ParserState.SYNC1
        self._payload_length = 0
        self._payload_buffer.clear()
        self._checksum = 0

    def _parse_payload(self) -> None:
        """
        解析 Payload 数据

        遍历 Payload，根据 Code 字段提取不同类型的数据
        """
        idx = 0
        while idx < len(self._payload_buffer):
            code = self._payload_buffer[idx]
            idx += 1

            # 处理扩展代码（0x55 前缀，本项目暂不使用）
            if code == 0x55:
                continue

            # 单字节值代码（信号质量、专注度、放松度）
            if code == DataCode.SIGNAL_QUALITY:
                if idx < len(self._payload_buffer):
                    self._handle_signal_quality(self._payload_buffer[idx])
                    idx += 1

            elif code == DataCode.ATTENTION:
                if idx < len(self._payload_buffer):
                    self._attention = self._payload_buffer[idx]
                    idx += 1

            elif code == DataCode.MEDITATION:
                if idx < len(self._payload_buffer):
                    self._meditation = self._payload_buffer[idx]
                    idx += 1

            # 多字节值代码（EEG Power）
            elif code == DataCode.EEG_POWER:
                if idx < len(self._payload_buffer):
                    length = self._payload_buffer[idx]
                    idx += 1

                    if length == self.EEG_POWER_LENGTH and idx + length <= len(self._payload_buffer):
                        self._parse_eeg_power(self._payload_buffer[idx:idx + length])
                        idx += length

            else:
                # 未知代码，尝试跳过
                # 如果代码 >= 0x80，下一个字节是长度
                if code >= 0x80:
                    if idx < len(self._payload_buffer):
                        length = self._payload_buffer[idx]
                        idx += 1 + length
                else:
                    idx += 1

    def _handle_signal_quality(self, value: int) -> None:
        """
        处理信号质量数据

        Args:
            value: 信号质量值 (0=好, 200=无信号)
        """
        self._signal_quality = value

        # 检查是否为异常值（头戴未佩戴好）
        if value in self.POOR_SIGNAL_VALUES:
            if self._on_poor_signal:
                self._on_poor_signal(value)

    def _parse_eeg_power(self, data: bytes) -> None:
        """
        解析 EEG Power 数据（核心算法）

        将 24 个字节（8 频段 × 3 字节）转换为 8 个 24-bit 无符号整数。
        使用 C-style 位移操作，便于未来移植到嵌入式平台。

        Args:
            data: 24 字节的 EEG Power 数据
        """
        if len(data) != self.EEG_POWER_LENGTH:
            return

        # 每 3 个字节组合成一个 24-bit 能量值
        for i in range(8):
            offset = i * 3
            byte1 = data[offset]      # 高字节
            byte2 = data[offset + 1]  # 中字节
            byte3 = data[offset + 2]  # 低字节

            # C-style 位移拼接（大端序）
            power_value = (byte1 << 16) | (byte2 << 8) | byte3
            self._eeg_power[i] = power_value

        # 触发回调（放宽信号质量限制，允许所有非 200 的信号）
        if (self._signal_quality < 200 and
            self._signal_quality not in self.POOR_SIGNAL_VALUES and
            self._on_eeg_power_received):
            eeg_data = {
                'delta': self._eeg_power[EEGBand.DELTA],
                'theta': self._eeg_power[EEGBand.THETA],
                'low_alpha': self._eeg_power[EEGBand.LOW_ALPHA],
                'high_alpha': self._eeg_power[EEGBand.HIGH_ALPHA],
                'low_beta': self._eeg_power[EEGBand.LOW_BETA],
                'high_beta': self._eeg_power[EEGBand.HIGH_BETA],
                'low_gamma': self._eeg_power[EEGBand.LOW_GAMMA],
                'mid_gamma': self._eeg_power[EEGBand.MID_GAMMA],
                'signal_quality': self._signal_quality,
                'attention': self._attention,
                'meditation': self._meditation
            }
            self._on_eeg_power_received(eeg_data)

    def is_signal_good(self) -> bool:
        """
        检查信号质量是否良好

        Returns:
            True: 信号良好 | False: 信号差或头戴未佩戴好
        """
        return (self._signal_quality < 200 and
                self._signal_quality not in self.POOR_SIGNAL_VALUES)


# ============================================================================
# Part 2: 数据源接口 (HAL Layer)
# ============================================================================

class DataSource:
    """数据源抽象基类"""

    def open(self) -> bool:
        """打开数据源"""
        raise NotImplementedError

    def read_byte(self) -> Optional[int]:
        """读取一个字节"""
        raise NotImplementedError

    def close(self):
        """关闭数据源"""
        raise NotImplementedError

    def is_available(self) -> bool:
        """检查是否有数据可读"""
        raise NotImplementedError


class SerialDataSource(DataSource):
    """串口数据源"""

    def __init__(self, port: str, baudrate: int = 9600):
        self.port = port
        self.baudrate = baudrate
        self.serial = None
        self.last_error = ""

    def open(self) -> bool:
        """打开串口"""
        try:
            import serial
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=8,
                parity='N',
                stopbits=1,
                timeout=1
            )
            print(f"[串口模式] 已连接: {self.port} @ {self.baudrate} bps")
            return True
        except ImportError as e:
            error_msg = f"缺少 pyserial 库，请运行: pip install pyserial"
            print(f"[错误] {error_msg}")
            self.last_error = error_msg
            return False
        except Exception as e:
            error_msg = f"无法打开串口 {self.port}: {str(e)}"
            print(f"[错误] {error_msg}")
            self.last_error = error_msg
            return False

    def read_byte(self) -> Optional[int]:
        """从串口读取一个字节"""
        if self.serial and self.serial.in_waiting > 0:
            data = self.serial.read(1)
            if data:
                return data[0]
        return None

    def close(self):
        """关闭串口"""
        if self.serial and self.serial.is_open:
            self.serial.close()
            print("[串口模式] 已断开连接")

    def is_available(self) -> bool:
        """检查串口是否有数据"""
        return self.serial and self.serial.in_waiting > 0


class FileDataSource(DataSource):
    """文件数据源（读取 Rawdata.txt 格式的十六进制数据）"""

    def __init__(self, file_path: str, speed_factor: float = 1.0):
        """
        Args:
            file_path: 数据文件路径
            speed_factor: 播放速度倍率（1.0=原速，2.0=2倍速）
        """
        self.file_path = file_path
        self.speed_factor = speed_factor
        self.byte_stream = []
        self.index = 0
        self.last_read_time = 0
        self.byte_interval = 1.0 / (9600 / 10) / speed_factor  # 模拟 9600 波特率

    def open(self) -> bool:
        """打开并解析文件"""
        try:
            with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # 解析十六进制字符串（格式：02 FF 3E 40 AA AA ...）
            # 跳过时间戳格式（如 [23:20:52.742]）和其他非十六进制字符
            hex_values = content.split()
            self.byte_stream = []
            for h in hex_values:
                h = h.strip()
                # 跳过空字符串和时间戳（以 [ 开头）
                if not h or h.startswith('['):
                    continue
                # 尝试解析为十六进制
                try:
                    self.byte_stream.append(int(h, 16))
                except ValueError:
                    # 跳过无法解析的字符串
                    continue

            print(f"[文件模式] 已加载: {self.file_path}")
            print(f"[文件模式] 数据大小: {len(self.byte_stream)} 字节")
            print(f"[文件模式] 播放速度: {self.speed_factor}x")
            self.last_read_time = time.time()
            return True
        except FileNotFoundError:
            print(f"[错误] 文件不存在: {self.file_path}")
            return False
        except Exception as e:
            print(f"[错误] 文件读取失败: {e}")
            return False

    def read_byte(self) -> Optional[int]:
        """
        从文件读取一个字节（模拟串口速率）

        Returns:
            字节值 (0-255) 或 None（文件结束）
        """
        if self.index >= len(self.byte_stream):
            return None

        # 模拟串口速率（避免文件读取过快）
        current_time = time.time()
        if current_time - self.last_read_time < self.byte_interval:
            time.sleep(self.byte_interval - (current_time - self.last_read_time))

        byte_val = self.byte_stream[self.index]
        self.index += 1
        self.last_read_time = time.time()
        return byte_val

    def close(self):
        """关闭文件数据源"""
        print(f"[文件模式] 播放完成，共处理 {self.index} 字节")

    def is_available(self) -> bool:
        """检查是否还有数据"""
        return self.index < len(self.byte_stream)


# ============================================================================
# Part 3: 应用层 (Application Layer)
# ============================================================================

class EEGMonitor:
    """EEG 数据监控应用"""

    def __init__(self, data_source: DataSource):
        self.data_source = data_source
        self.parser = TGAMParser()
        self.packet_count = 0
        self.poor_signal_count = 0

        # 注册回调
        self.parser.set_eeg_power_callback(self._on_eeg_power)
        self.parser.set_poor_signal_callback(self._on_poor_signal)

    def _on_eeg_power(self, data: Dict[str, int]):
        """EEG Power 数据回调"""
        self.packet_count += 1

        # 打印 EEG 数据（每 1 秒一次）
        print(f"\n{'='*60}")
        print(f"[数据包 #{self.packet_count}]")
        print(f"  信号质量: {data['signal_quality']:3d}  | 专注度: {data['attention']:3d}  | 放松度: {data['meditation']:3d}")
        print(f"  Delta:      {data['delta']:8d}")
        print(f"  Theta:      {data['theta']:8d}")
        print(f"  LowAlpha:   {data['low_alpha']:8d}")
        print(f"  HighAlpha:  {data['high_alpha']:8d}")
        print(f"  LowBeta:    {data['low_beta']:8d}")
        print(f"  HighBeta:   {data['high_beta']:8d}")
        print(f"  LowGamma:   {data['low_gamma']:8d}")
        print(f"  MidGamma:   {data['mid_gamma']:8d}")
        print(f"{'='*60}")

    def _on_poor_signal(self, value: int):
        """信号质量异常回调"""
        self.poor_signal_count += 1
        if self.poor_signal_count == 1:
            print(f"\n[WARNING] 信号质量异常: 0x{value:02X} - 请调整头戴位置")

    def run(self):
        """主循环：读取数据并解析"""
        if not self.data_source.open():
            return

        print("\n正在监听脑电数据... (按 Ctrl+C 停止)")
        print("="*60)

        try:
            while True:
                # 读取字节并解析
                byte_val = self.data_source.read_byte()
                if byte_val is not None:
                    self.parser.parse_byte(byte_val)
                elif not self.data_source.is_available():
                    # 文件模式：数据读取完毕
                    break
                else:
                    # 串口模式：等待数据
                    time.sleep(0.01)

        except KeyboardInterrupt:
            print("\n\n用户中断，程序退出")

        finally:
            self.data_source.close()
            print("\n" + "="*60)
            print(f"统计信息:")
            print(f"  - EEG Power 数据包: {self.packet_count} 个")
            print(f"  - 信号质量异常: {self.poor_signal_count} 次")
            print("="*60)


# ============================================================================
# Part 4: 主程序入口
# ============================================================================

def list_serial_ports():
    """列出可用串口"""
    try:
        import serial.tools.list_ports
        ports = serial.tools.list_ports.comports()
        if not ports:
            print("未找到可用的串口设备")
            return []

        print("\n可用串口列表:")
        print("-"*60)
        for i, port in enumerate(ports, 1):
            print(f"{i}. {port.device} - {port.description}")
        print("-"*60)
        return [p.device for p in ports]
    except ImportError:
        print("[错误] 缺少 pyserial 库，请运行: pip install pyserial")
        return []


def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(
        description="TGAM 任务一集成脚本 - 串口状态机与频段数据解析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:

  模式 1 - 串口实时读取:
    python task1_integrated.py --mode serial --port COM6

  模式 2 - 文件模拟读取:
    python task1_integrated.py --mode file --file ../Data/Rawdata.txt
    python task1_integrated.py --mode file --file ../Data/Rawdata.txt --speed 2.0
        """
    )

    parser.add_argument(
        '--mode',
        choices=['serial', 'file'],
        required=True,
        help='运行模式：serial=串口实时读取，file=文件模拟读取'
    )

    parser.add_argument(
        '--port',
        help='串口名称（serial 模式必需，例如：COM6 或 /dev/ttyUSB0）'
    )

    parser.add_argument(
        '--baudrate',
        type=int,
        default=9600,
        help='串口波特率（默认：9600）'
    )

    parser.add_argument(
        '--file',
        help='数据文件路径（file 模式必需，例如：../Data/Rawdata.txt）'
    )

    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='文件播放速度倍率（仅 file 模式，默认：1.0）'
    )

    args = parser.parse_args()

    # 打印欢迎信息
    print("="*60)
    print("TGAM 任务一集成脚本")
    print("串口状态机与 EEG 频段数据解析")
    print("="*60)

    # 根据模式创建数据源
    data_source = None

    if args.mode == 'serial':
        # 串口模式
        if not args.port:
            # 列出可用串口
            ports = list_serial_ports()
            if not ports:
                print("\n请使用 --port 参数指定串口")
                return

            # 让用户选择
            try:
                choice = int(input("\n请选择串口编号: "))
                if 1 <= choice <= len(ports):
                    args.port = ports[choice - 1]
                else:
                    print("无效的选择")
                    return
            except (ValueError, KeyboardInterrupt):
                print("\n已取消")
                return

        data_source = SerialDataSource(args.port, args.baudrate)

    elif args.mode == 'file':
        # 文件模式
        if not args.file:
            print("[错误] file 模式需要 --file 参数")
            print("示例: python task1_integrated.py --mode file --file ../Data/Rawdata.txt")
            return

        data_source = FileDataSource(args.file, args.speed)

    # 运行监控程序
    if data_source:
        monitor = EEGMonitor(data_source)
        monitor.run()


if __name__ == "__main__":
    # main()
    # 下面的用于文件debug
    data_source = FileDataSource("Rawdata.txt", 1.0)
    if data_source:
        monitor = EEGMonitor(data_source)
        monitor.run()
