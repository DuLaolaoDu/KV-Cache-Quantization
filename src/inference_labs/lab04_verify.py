"""学生实现：Greedy Verification 和标准概率拒绝采样。"""

from .contracts import Decision


def verify_greedy(draft, target_ids, *, budget=None, eos_token_id=None) -> Decision:
    """target_ids 有 len(draft)+1 行预测。首拒时只用对应位置的预测。

    budget 为本轮最多可提交数；None 为不限，0 返回 Decision((), 0, None)。EOS 本身应提交。
    若预算或 EOS 在拒绝前结束，rejected_at 为 None。长度不符或负预算抛出 ValueError。
    """
    # TODO 04：提交可接受前缀、纠正或额外 Token，并处理预算及 EOS。
    raise NotImplementedError("实验 04：实现贪心验证")


def verify_sample(draft, p, q, *, generator, budget=None, eos_token_id=None) -> Decision:
    """p 为 [K+1,V]、q 为 [K,V] 的非负权重张量，都在同一设备。

    各行由实现归一化。形状、设备、负预算、非有限、负值、零质量行或不可能的草稿候选均抛出 ValueError。
    budget 与 eos_token_id 规则同 verify_greedy。用 generator 提供的随机性；首次拒绝后采样残差并结束本轮。
    """
    # TODO 04：在张量所在设备上归一化并进行接受、残差和额外采样。
    raise NotImplementedError("实验 04：实现概率验证")
