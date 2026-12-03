"""学生实现：GPU KV Block Table 与分页 Attention。"""


class PagedKV:
    def __init__(self, k_pages, v_pages):
        """两个物理池的形状均为 [P,Hkv,B,D]。"""
        self.k_pages = k_pages
        self.v_pages = v_pages
        self.block_size = k_pages.shape[-2]
        self.free = set(range(k_pages.shape[0]))
        self.tables = {}
        self.lengths = {}

    def append(self, request, k, v):
        """追加 [Hkv,T,D]。成功返回 True；容量不足返回 False，不改状态或张量。"""
        # TODO 02：优先填尾块，再分配页，按逻辑位置写入实际张量。
        raise NotImplementedError("实验 02：实现分页追加")

    def close(self, request):
        """回收请求持有的块。未知请求抛出 KeyError。"""
        # TODO 02：清理块表与长度，归还物理页。
        raise NotImplementedError("实验 02：实现回收")

    def attention(self, request, q):
        """从块表读取有效 K/V。q 是 [Hq,Q,D]，对应序列末尾 Q 个位置。"""
        # TODO 02：支持尾块、GQA、非连续或乱序页与绝对位置因果遮罩。
        raise NotImplementedError("实验 02：实现分页注意力")
