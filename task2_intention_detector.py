"""
TGAM 任务二：意图特征提取算法 (Intention Modeling)

基于 EEG Power 频段数据，提取用户的"专注/活跃"意图特征。
采用动态基线校准，避免个体差异导致的误判。

核心算法：
    Intention_Score = (Low_Beta + High_Beta) / (Low_Alpha + High_Alpha)

设计原则：
    - C-style 友好的架构，便于移植到嵌入式平台
    - 使用环形缓冲区（deque）模拟嵌入式内存管理
    - 事件驱动机制，支持回调函数
"""

from collections import deque
from typing import Optional, Callable, Dict
import time


class IntentionDetector:
    """
    意图特征提取器

    通过分析 Alpha 波和 Beta 波的能量比值，识别用户的专注/活跃意图。
    采用动态基线校准，适应不同个体的脑电特征。
    """

    def __init__(
        self,
        baseline_window: int = 10,
        trigger_threshold: float = 1.5,
        trigger_duration: int = 2
    ):
        """
        初始化意图检测器

        Args:
            baseline_window: 动态基线窗口大小（秒），默认 10 秒
            trigger_threshold: 触发阈值倍数，默认 1.5 倍基线
            trigger_duration: 持续时间要求（秒），默认 2 秒
        """
        # 配置参数（可调节）
        self.baseline_window = baseline_window
        self.trigger_threshold = trigger_threshold
        self.trigger_duration = trigger_duration

        # 使用 deque 实现环形缓冲（模拟嵌入式环形队列）
        # maxlen 限制队列长度，自动丢弃最旧的数据
        self.score_history = deque(maxlen=baseline_window)

        # 触发状态机
        self.trigger_counter = 0  # 持续触发计数器
        self.last_triggered_time = 0  # 上次触发时间（防抖）

        # 统计信息
        self.total_processed = 0
        self.total_triggered = 0

        # 回调函数（事件驱动）
        self._on_intention_detected: Optional[Callable] = None
        self._on_score_updated: Optional[Callable] = None

    def set_intention_callback(
        self,
        callback: Callable[[float, float, Dict], None]
    ):
        """
        设置意念触发回调

        Args:
            callback: 回调函数，签名为 callback(score, baseline, context)
                - score: 当前意图得分
                - baseline: 动态基线值
                - context: 上下文信息（包含原始 EEG 数据）
        """
        self._on_intention_detected = callback

    def set_score_update_callback(
        self,
        callback: Callable[[float, float, int], None]
    ):
        """
        设置得分更新回调（用于实时可视化）

        Args:
            callback: 回调函数，签名为 callback(score, baseline, trigger_counter)
                - score: 当前意图得分
                - baseline: 动态基线值
                - trigger_counter: 触发计数器
        """
        self._on_score_updated = callback

    def process_eeg_power(self, eeg_data: Dict[str, int]) -> None:
        """
        处理 EEG Power 数据，计算意图得分

        Args:
            eeg_data: EEG 频段数据字典，包含：
                - low_alpha: Low Alpha 能量
                - high_alpha: High Alpha 能量
                - low_beta: Low Beta 能量
                - high_beta: High Beta 能量
                - signal_quality: 信号质量
        """
        self.total_processed += 1

        # 提取频段能量值（C-style 变量命名）
        low_alpha = eeg_data.get('low_alpha', 0)
        high_alpha = eeg_data.get('high_alpha', 0)
        low_beta = eeg_data.get('low_beta', 0)
        high_beta = eeg_data.get('high_beta', 0)

        # 计算分子和分母（Beta 波总能量 / Alpha 波总能量）
        beta_sum = low_beta + high_beta
        alpha_sum = low_alpha + high_alpha

        # 防止除零错误（Alpha 波能量为 0 时跳过）
        if alpha_sum == 0:
            return

        # 计算意图得分（C-style：使用整数运算，结果转为浮点）
        # 公式：Intention_Score = (Low_Beta + High_Beta) / (Low_Alpha + High_Alpha)
        intention_score = beta_sum / alpha_sum

        # 添加到历史记录（环形缓冲，自动丢弃最旧数据）
        self.score_history.append(intention_score)

        # 计算动态基线（移动平均）
        baseline = self._calculate_baseline()

        # 触发 score_update 回调（用于实时可视化）
        if self._on_score_updated:
            self._on_score_updated(intention_score, baseline, self.trigger_counter)

        # 检查是否满足触发条件
        self._check_trigger(intention_score, baseline, eeg_data)

    def _calculate_baseline(self) -> float:
        """
        计算动态基线（移动平均）

        Returns:
            动态基线值（过去 N 秒的平均意图得分）
        """
        if len(self.score_history) == 0:
            return 0.0

        # 使用移动平均（模拟嵌入式环境中的累加求和）
        # C-style: 使用 sum() 和 len() 而非 numpy.mean()
        total = sum(self.score_history)
        count = len(self.score_history)
        baseline = total / count

        return baseline

    def _check_trigger(
        self,
        intention_score: float,
        baseline: float,
        eeg_data: Dict[str, int]
    ) -> None:
        """
        检查是否满足触发条件

        触发逻辑（状态机）：
            1. 当前得分 > 基线 × 阈值倍数 -> 计数器 +1
            2. 计数器 >= 持续时间要求 -> 触发事件
            3. 当前得分 <= 基线 × 阈值倍数 -> 计数器归零

        Args:
            intention_score: 当前意图得分
            baseline: 动态基线值
            eeg_data: 原始 EEG 数据（用于回调上下文）
        """
        # 数据积累不足，不触发（至少需要 baseline_window 个数据点）
        if len(self.score_history) < self.baseline_window:
            return

        # 基线为 0，无法判断（异常情况）
        if baseline == 0:
            return

        # 计算触发阈值
        trigger_level = baseline * self.trigger_threshold

        # 判断是否超过阈值
        if intention_score > trigger_level:
            # 超过阈值，计数器递增
            self.trigger_counter += 1

            # 持续时间达到要求 -> 触发事件
            if self.trigger_counter >= self.trigger_duration:
                self._fire_intention_event(intention_score, baseline, eeg_data)

        else:
            # 未超过阈值，重置计数器
            self.trigger_counter = 0

    def _fire_intention_event(
        self,
        intention_score: float,
        baseline: float,
        eeg_data: Dict[str, int]
    ) -> None:
        """
        触发意念检测事件

        Args:
            intention_score: 触发时的意图得分
            baseline: 触发时的基线值
            eeg_data: 触发时的原始 EEG 数据
        """
        current_time = time.time()

        # 防抖：距离上次触发至少 3 秒（避免重复触发）
        if current_time - self.last_triggered_time < 3.0:
            return

        # 更新统计信息
        self.total_triggered += 1
        self.last_triggered_time = current_time

        # 重置计数器（避免连续触发）
        self.trigger_counter = 0

        # 构建上下文信息
        context = {
            'eeg_data': eeg_data,
            'score': intention_score,
            'baseline': baseline,
            'threshold': self.trigger_threshold,
            'trigger_count': self.total_triggered,
            'timestamp': current_time
        }

        # 触发回调
        if self._on_intention_detected:
            self._on_intention_detected(intention_score, baseline, context)

    def reset(self) -> None:
        """重置检测器状态（清空历史数据）"""
        self.score_history.clear()
        self.trigger_counter = 0
        self.last_triggered_time = 0
        self.total_processed = 0
        self.total_triggered = 0

    def get_statistics(self) -> Dict[str, any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        return {
            'total_processed': self.total_processed,
            'total_triggered': self.total_triggered,
            'baseline_window': self.baseline_window,
            'trigger_threshold': self.trigger_threshold,
            'trigger_duration': self.trigger_duration,
            'history_size': len(self.score_history),
            'current_baseline': self._calculate_baseline()
        }


# ============================================================================
# Part 2: 集成测试应用（演示用）
# ============================================================================

class IntentionMonitor:
    """集成意图检测器的 EEG 监控应用"""

    def __init__(self, data_source, detector: IntentionDetector):
        """
        Args:
            data_source: 数据源（串口或文件）
            detector: 意图检测器实例
        """
        # 导入 Task 1 的解析器
        from task1_integrated import TGAMParser

        self.data_source = data_source
        self.detector = detector
        self.parser = TGAMParser()

        # 注册回调链：Parser -> Detector -> Monitor
        self.parser.set_eeg_power_callback(self._on_eeg_power)
        self.detector.set_intention_callback(self._on_intention_detected)
        self.detector.set_score_update_callback(self._on_score_updated)

    def _on_eeg_power(self, eeg_data: Dict[str, int]):
        """接收 EEG Power 数据，转发给意图检测器"""
        self.detector.process_eeg_power(eeg_data)

    def _on_score_updated(self, score: float, baseline: float, trigger_counter: int):
        """得分更新回调（实时显示）"""
        # 计算触发进度百分比
        progress = (trigger_counter / self.detector.trigger_duration) * 100

        # 打印实时信息（单行刷新）
        print(
            f"\r[实时] 意图得分: {score:.3f} | 基线: {baseline:.3f} | "
            f"触发进度: {progress:5.1f}% [{trigger_counter}/{self.detector.trigger_duration}]",
            end='', flush=True
        )

    def _on_intention_detected(self, score: float, baseline: float, context: Dict):
        """意念触发回调"""
        print(f"\n\n{'='*60}")
        print(f"[*** 强意念触发 ***]")
        print(f"  触发时刻: {time.strftime('%H:%M:%S', time.localtime(context['timestamp']))}")
        print(f"  意图得分: {score:.3f}")
        print(f"  动态基线: {baseline:.3f}")
        print(f"  触发倍数: {score / baseline:.2f}x")
        print(f"  累计触发: {context['trigger_count']} 次")
        print(f"{'='*60}\n")

    def run(self):
        """主循环：读取数据 -> 解析 -> 意图检测"""
        if not self.data_source.open():
            return

        print("\n正在监听意图特征... (按 Ctrl+C 停止)")
        print(f"配置参数:")
        print(f"  - 基线窗口: {self.detector.baseline_window} 秒")
        print(f"  - 触发阈值: {self.detector.trigger_threshold}x 基线")
        print(f"  - 持续时间: {self.detector.trigger_duration} 秒")
        print("="*60)

        try:
            while True:
                byte_val = self.data_source.read_byte()
                if byte_val is not None:
                    self.parser.parse_byte(byte_val)
                elif not self.data_source.is_available():
                    break
                else:
                    time.sleep(0.01)

        except KeyboardInterrupt:
            print("\n\n用户中断，程序退出")

        finally:
            self.data_source.close()
            stats = self.detector.get_statistics()
            print("\n" + "="*60)
            print("统计信息:")
            print(f"  - 处理数据包: {stats['total_processed']} 个")
            print(f"  - 意念触发: {stats['total_triggered']} 次")
            print(f"  - 最终基线: {stats['current_baseline']:.3f}")
            print("="*60)


# ============================================================================
# Part 3: 主程序入口
# ============================================================================

def main():
    """主程序入口"""
    import argparse
    from task1_integrated import SerialDataSource, FileDataSource

    parser = argparse.ArgumentParser(
        description="TGAM 任务二 - 意图特征提取算法",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:

  串口实时模式:
    python task2_intention_detector.py --mode serial --port COM6

  文件模拟模式:
    python task2_intention_detector.py --mode file --file ../Data/Rawdata.txt --speed 5.0

  自定义触发参数:
    python task2_intention_detector.py --mode file --file ../Data/Rawdata.txt \\
        --baseline 10 --threshold 1.5 --duration 2
        """
    )

    parser.add_argument(
        '--mode',
        choices=['serial', 'file'],
        required=True,
        help='运行模式：serial=串口实时，file=文件模拟'
    )

    parser.add_argument(
        '--port',
        help='串口名称（serial 模式必需）'
    )

    parser.add_argument(
        '--baudrate',
        type=int,
        default=9600,
        help='串口波特率（默认 9600）'
    )

    parser.add_argument(
        '--file',
        help='数据文件路径（file 模式必需）'
    )

    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='文件播放速度（file 模式，默认 1.0）'
    )

    parser.add_argument(
        '--baseline',
        type=int,
        default=10,
        help='动态基线窗口大小（秒，默认 10）'
    )

    parser.add_argument(
        '--threshold',
        type=float,
        default=1.5,
        help='触发阈值倍数（默认 1.5）'
    )

    parser.add_argument(
        '--duration',
        type=int,
        default=2,
        help='持续时间要求（秒，默认 2）'
    )

    args = parser.parse_args()

    # 打印欢迎信息
    print("="*60)
    print("TGAM 任务二：意图特征提取算法")
    print("基于 Alpha/Beta 波比值的动态基线检测")
    print("="*60)

    # 创建数据源
    if args.mode == 'serial':
        if not args.port:
            from task1_integrated import list_serial_ports
            ports = list_serial_ports()
            if not ports:
                print("\n请使用 --port 参数指定串口")
                return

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
        if not args.file:
            print("[错误] file 模式需要 --file 参数")
            return

        data_source = FileDataSource(args.file, args.speed)

    else:
        print("[错误] 未知模式")
        return

    # 创建意图检测器
    detector = IntentionDetector(
        baseline_window=args.baseline,
        trigger_threshold=args.threshold,
        trigger_duration=args.duration
    )

    # 运行监控程序
    monitor = IntentionMonitor(data_source, detector)
    monitor.run()


if __name__ == "__main__":
    main()
