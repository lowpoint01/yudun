"""Explicit execution protocols; no auto-tuning on independent test answers."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    precision: str
    effective_batch: int
    microbatch: int
    dynamic_padding: bool
    inference_batch: int
    pin_memory: bool
    description: str

    def manifest(self):
        return asdict(self)


DEFAULT_PROFILE = 'reference_fp32'
PROFILES = {
    DEFAULT_PROFILE: ExecutionProfile(DEFAULT_PROFILE, 'fp32', 16, 16, False, 32, False,
        '原参考协议：FP32/有效batch16/固定padding；用于保留历史研究预算。'),
    'optimized_bf16_16': ExecutionProfile('optimized_bf16_16', 'bf16', 16, 16, True, 128, True,
        '同有效batch16：BF16+动态padding+锁页搬运；数值轨迹不同，需验证效果。'),
    'matched_fp32_128': ExecutionProfile('matched_fp32_128', 'fp32', 128, 16, False, 128, True,
        '大批量对照：有效batch128，FP32微批16累积8次；不是原batch16训练协议。'),
    'throughput_bf16_128': ExecutionProfile('throughput_bf16_128', 'bf16', 128, 128, True, 128, True,
        '大批量候选：BF16/有效batch128/动态padding；须与有效batch128对照，不冒称原协议等价。'),
    'throughput_bf16_256': ExecutionProfile('throughput_bf16_256', 'bf16', 256, 256, True, 256, True,
        '高吞吐档：BF16/有效batch256/动态padding；2026-11-20基准显示同卡利用率已满、吞吐约为参考协议4.25倍；数值轨迹不同，不冒称参考协议等价。'),
}


def resolve_profile(name=DEFAULT_PROFILE):
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError('未知执行配置；不接受未登记的精度或批量。')
    return PROFILES[name]


def microbatch_slices(ids, attention, labels, profile):
    """CPU slicing before transfer; padding uses attention, never label or truth."""
    if len(ids) == 0 or len(ids) != len(labels) or attention.shape != ids.shape:
        raise ValueError('训练批次为空或未对齐。')
    for start in range(0, len(ids), profile.microbatch):
        stop = min(start + profile.microbatch, len(ids))
        mask = attention[start:stop]
        length = ids.shape[1]
        if profile.dynamic_padding:
            length = min(length, max(8, ((int(mask.sum(1).max()) + 7) // 8) * 8))
        yield ids[start:stop, :length], mask[:, :length], labels[start:stop], (stop - start) / len(ids)
