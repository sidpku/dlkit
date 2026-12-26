"""可选的有序稀疏矩阵还原。仅在指定 backend="numba" 时加载。"""

import numpy as np
from numba import njit


@njit(cache=True)
def _coo(row, column, data, out):
    previous = -1
    for k in range(data.size):
        i, j = row[k], column[k]
        if i < 0 or i >= out.shape[0] or j < 0 or j >= out.shape[1]:
            raise ValueError("坐标超出索引范围")
        offset = i * out.shape[1] + j
        if offset <= previous:
            return False
        previous = offset
        out[i, j] = data[k]
    return True


@njit(cache=True)
def _compressed(indptr, indices, data, out):
    # 入口已验证指针长度及首尾值，在访问数据前逐段检查中间边界。
    start = 0
    for i in range(out.shape[0]):
        end = indptr[i + 1]
        if end < start or end > data.size:
            raise ValueError("indptr 超出范围或非单调")
        previous = -1
        for k in range(start, end):
            j = indices[k]
            if j < 0 or j >= out.shape[1]:
                raise ValueError("坐标超出索引范围")
            if j <= previous:
                return False
            previous = j
            out[i, j] = data[k]
        start = end
    return True


def scatter(major, minor, data, rows, columns, coo):
    """不支持的类型及非严格有序坐标交回 NumPy 完整校验，未完成的输出不返回。"""
    if (major.dtype not in (np.int32, np.int64) or minor.dtype != major.dtype
            or data.dtype not in (np.float32, np.float64, np.int32, np.int64)):
        return None
    out = np.zeros((rows, columns), dtype=data.dtype)
    kernel = _coo if coo else _compressed
    return out if kernel(major, minor, data, out) else None
