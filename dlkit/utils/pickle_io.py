"""支持可选 gzip 压缩的逐记录 Pickle 流。只读取可信来源。"""

import gzip
import pickle
from contextlib import nullcontext
from os import PathLike
from pathlib import Path
from typing import Any, Iterable, Iterator


def write_pickle(path: str | PathLike, records: Iterable[Any], *, compresslevel: int | None = None) -> int:
    """流式写入新文件，返回记录数。默认写纯 Pickle，0–9 使用对应级别的 gzip。"""
    count = 0
    if compresslevel is None:
        stream = open(path, "xb")
    else:
        if type(compresslevel) is not int:
            raise TypeError("compresslevel 必须为整数或 None")
        if not 0 <= compresslevel <= 9:
            raise ValueError("compresslevel 必须在 0 到 9 之间")
        stream = gzip.open(path, "xb", compresslevel=compresslevel)
    try:
        with stream:
            for record in records:
                pickle.dump(record, stream, protocol=5)
                count += 1
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return count


def read_pickle(source) -> Iterator[Any]:
    """自动识别 gzip，迭代路径或支持 peek 的二进制流。调用方传入的流由调用方关闭。"""
    context = open(source, "rb") if isinstance(source, (str, PathLike)) else nullcontext(source)
    with context as raw:
        compressed = raw.peek(2).startswith(b"\x1f\x8b")
        reader = gzip.GzipFile(fileobj=raw, mode="rb") if compressed else nullcontext(raw)
        with reader as stream:
            # 仅记录边界的 EOF 表示结束，保留截断记录和 gzip 校验错误。
            while stream.peek(1):
                yield pickle.load(stream)
