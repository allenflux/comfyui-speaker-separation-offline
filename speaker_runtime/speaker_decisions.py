"""协调自动人数证据：时间表只能支持接近的候选，不能强制覆盖模型强判断。"""
import math
import numpy as np


def choose_local_count(logits, counts, proposed_floor):
    scores = np.asarray(logits, dtype='float64')
    counts = list(counts)
    if scores.shape != (len(counts),) or not len(counts) or not np.isfinite(scores).all():
        raise ValueError('人数选择器输出无效')
    if len(set(counts)) != len(counts) or any(c not in range(1, 6) for c in counts):
        raise ValueError('局部人数候选无效')
    if proposed_floor not in counts:
        raise ValueError('时间表人数提示超出候选范围')
    raw_index = int(scores.argmax())
    raw = counts[raw_index]
    selected = raw
    reason = 'selector_agrees_with_floor'
    support = None
    if raw < proposed_floor:
        difference = float(scores[counts.index(proposed_floor)]-scores[raw_index])
        support = math.exp(max(-700, difference))
        # 仅当候选得分至少为首选的一半时，用时间表打破接近的判断。
        # 这是固定工程阈值，不是校准后的说话人数概率。
        if difference >= -math.log(2):
            selected = proposed_floor
            reason = 'diarization_supports_close_alternative'
        else:
            reason = 'count_conflict_preserve_selector'
    return selected, {'raw_predicted_count': raw, 'automatic_count_floor': proposed_floor,
                      'count_policy': reason, 'relative_selector_support': support,
                      'count_threshold_calibrated': False}
