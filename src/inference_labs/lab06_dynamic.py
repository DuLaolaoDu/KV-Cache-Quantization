"""学生实现：根据已观测到的运行状态选择 Draft Length。"""


class AdaptivePolicy:
    def __call__(self, history, observations):
        """返回 0、1、2 或 4。0 为本轮不提草稿。

        history 是已提交的 Token；observations 是先前完成轮次的 Observation 序列。
        可以维护请求内状态，不得读取本轮待验证结果。
        """
        # TODO 06：实现一个会随观测改变 K 的策略。
        raise NotImplementedError("实验 06：实现动态 K 控制")
