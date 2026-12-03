"""学生实现：缓存身份、共享、回收与真实 K/V 续算。"""


class BlockPool:
    """教师提供物理 ID 和载荷容器，生命周期由学生的索引管理。"""

    def __init__(self, capacity):
        self.free = set(range(capacity))
        self.payloads = {}

    def take(self, payload):
        if not self.free:
            raise MemoryError("物理块池已满")
        block = min(self.free)
        self.free.remove(block)
        self.payloads[block] = payload
        return block

    def read(self, block):
        return self.payloads[block]

    def put(self, block):
        del self.payloads[block]
        self.free.add(block)


class PrefixCache:
    def __init__(self, capacity, block_size):
        self.pool = BlockPool(capacity)
        self.block_size = block_size

    def block_hash(self, parent, tokens, salt):
        """返回可复现的摘要。根块无前驱；可选 salt 用于隔离。"""
        # TODO 03：编码前驱、块内容和隔离域。
        raise NotImplementedError("实验 03：实现块身份")

    def lookup(self, request, token_ids, salt=None):
        """打开请求，持有连续命中的完整块，返回物理 ID 元组。"""
        # TODO 03：匹配语义身份，固定命中块，并登记未命中的请求。
        raise NotImplementedError("实验 03：实现前缀查找")

    def insert(self, request, payloads):
        """按逻辑顺序登记 lookup 未命中的完整块，每块一个载荷。

        返回全部完整块 ID。若别的请求已经登记同一个块，则持有其载荷。
        空闲块不足时自动淘汰无引用块；仍不足时抛出 MemoryError，且不部分提交。
        """
        # TODO 03：处理交错插入、无引用块自动淘汰、容量不足和空闲块回收。
        raise NotImplementedError("实验 03：实现缓存登记")

    def release(self, request):
        """释放请求对所有块的引用。零引用块仍可命中，也可淘汰。"""
        # TODO 03：维护引用和可回收资格。
        raise NotImplementedError("实验 03：实现请求释放")

    def evict(self):
        """只淘汰无引用块。先移除旧索引，再归还物理 ID。"""
        # TODO 03：返回回收的 ID，无候选时返回 None。
        raise NotImplementedError("实验 03：实现淘汰")


def prefill(model, cache, request, input_ids, salt=None, *, logits_to_keep=0):
    """返回 (logits, reused_tokens)。新请求只把后缀送入目标模型。

    用 input_ids[:-1] 查询，也只登记 input_ids[:-1] 中未命中的完整块。
    透传 logits_to_keep（为 0 时返回后缀各位置 Logits；对齐完整前向时传入不超过后缀长度的正整数）。
    """
    # TODO 03：拼接真实逐层 K/V；保证已缓存张量有独立存储，无论正常返回或异常都释放请求引用。
    raise NotImplementedError("实验 03：实现 GPU 前缀复用")
