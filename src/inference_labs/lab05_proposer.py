"""学生实现：由已提交历史产生 N-gram 或 Suffix 候选。"""


class HistoryProposer:
    def __init__(self, min_match=2, max_match=5):
        self.min_match = min(min_match, max_match)
        self.max_match = max_match

    def __call__(self, history, limit):
        """返回至多 limit 个 Token。较早匹配片段不得与当前后缀重叠（匹配结束下标不超过 len(history) - m）。

        匹配后缀长度 m 在 [min_match, max_match] 内（优先更长匹配）。
        候选只能来自历史中该匹配片段之后的连续 Token。无匹配或 limit 为 0 返回空列表。
        若维护索引，要能处理历史增长；只索引已提交历史。
        """
        # TODO 05：实现至少一种检索算法，定义并记录多重匹配的选取规则。
        raise NotImplementedError("实验 05：实现历史候选生成")
