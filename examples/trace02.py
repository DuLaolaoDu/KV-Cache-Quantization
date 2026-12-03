"""用学生的分页器在 CPU 上追加五个 Token，记录它们实际所在的物理槽。"""
import json

import torch
from inference_labs.lab02_paged import PagedKV

pages = torch.zeros(5, 1, 2, 1)
pager = PagedKV(pages, pages.clone())
k = torch.arange(10, 15, dtype=torch.float32).view(1, 5, 1)
v = k + 10
trace = []


def append(req, keys, values):
    if pager.append(req, keys, values) is not True:
        raise RuntimeError(f"{req} 追加失败")


def record(event):
    table, n = list(pager.tables.get("q", ())), pager.lengths.get("q", 0)
    slots = []
    for i in range(n):
        page, offset = table[i // 2], i % 2
        slots.append([page, offset, pager.k_pages[page, 0, offset, 0].item(),
                      pager.v_pages[page, 0, offset, 0].item()])
    trace.append({"event": event, "length": n, "table": table, "free": sorted(pager.free), "slots": slots})


for i in range(5):
    append(f"hold-{i}", k[:, :1], v[:, :1])
owner = {table[0]: req for req, table in pager.tables.items()}
for page, start, stop in [(4, 0, 1), (1, 1, 3), (3, 3, 5)]:
    pager.close(owner[page])
    record(f"before {start}:{stop}")
    append("q", k[:, start:stop], v[:, start:stop])
    record(f"after {start}:{stop}")
pager.close("q")
record("close q")
print(json.dumps(trace, indent=2))
