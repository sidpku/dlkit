"""二维 NumPy 矩阵与 COO、CSR、CSC 字典之间的转换。"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

_MAX_INDEX = np.iinfo(np.intp).max
_MAX_INT32 = np.iinfo(np.int32).max


def _mode(mode: str) -> str:
    if not isinstance(mode, str) or mode.lower() not in ("coo", "csr", "csc"):
        raise ValueError("mode 必须是 COO、CSR 或 CSC")
    return mode.lower()


def _shape(values: ArrayLike) -> tuple[int, int]:
    if type(values) is tuple and len(values) == 2 and type(values[0]) is int and type(values[1]) is int:
        rows, columns = values
    else:
        shape = np.asarray(values)
        if shape.shape != (2,) or shape.dtype.kind not in "iu":
            raise ValueError("shape 必须包含两个整数维度")
        rows, columns = map(int, shape)
    if rows < 0 or columns < 0 or max(rows, columns, rows * columns) > _MAX_INDEX:
        raise ValueError("shape 超出索引范围")
    return rows, columns


def _nonzero_offsets(view: np.ndarray) -> np.ndarray:
    """分块生成布尔掩码，限制临时空间。转置视图也按逻辑行扫描。"""
    rows, columns = view.shape
    if not view.size:
        return np.empty(0, dtype=np.intp)
    step = max(1, 65536 // columns)
    blocks = []
    for start in range(0, rows, step):
        offsets = np.flatnonzero(np.not_equal(view[start:start + step], 0, order="C"))
        if offsets.size:
            offsets += start * columns
            blocks.append(offsets)
    if not blocks:
        return np.empty(0, dtype=np.intp)
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)


def dense_to_sparse(dense: ArrayLike, mode: str = "coo") -> dict:
    """只存储非零元素。COO 返回 shape/row/column/value，CSR、CSC 返回 shape/indptr/indices/data。"""
    mode = _mode(mode)
    matrix = np.asarray(dense)
    if matrix.ndim != 2 or matrix.dtype.kind not in "buifc":
        raise ValueError("dense 必须是二维数值或布尔矩阵")

    view = matrix.T if mode == "csc" else matrix
    rows, columns = view.shape
    flat = _nonzero_offsets(view)
    data = view.ravel()[flat] if view.flags.c_contiguous else view.flat[flat]
    index_type = np.int32 if max(rows, columns, flat.size) <= _MAX_INT32 else np.int64
    if mode == "coo":
        # 选择中间计算位宽时要考虑线性偏移可能大于任一维度。
        offset_type = np.int32 if max(view.size, columns) <= _MAX_INT32 else np.int64
        major, minor = np.divmod(flat, columns, dtype=offset_type)
        return dict(shape=matrix.shape, row=major.astype(index_type, copy=False),
                    column=minor.astype(index_type, copy=False), value=data)

    # 有序偏移中每行起点的插入位置就是行指针。空行对应相同的相邻指针。
    starts = np.arange(rows + 1, dtype=np.intp) * columns
    indptr = flat.searchsorted(starts).astype(index_type, copy=False)
    indices = (flat % columns).astype(index_type, copy=False)
    return dict(shape=matrix.shape, indptr=indptr, indices=indices, data=data)


def _indices(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{name} 必须是一维整数数组")
    # JSON 中的空列表没有元素类型，NumPy 默认推断为 float64。
    return array if array.size else np.empty(0, dtype=np.intp)


def _check_bounds(array: np.ndarray, limit: int) -> None:
    if array.size and (int(array.min()) < 0 or int(array.max()) >= limit):
        raise ValueError("坐标超出索引范围")


def _offsets(major, minor, rows, columns, coo):
    _check_bounds(minor, columns)
    # 仅在最终索引赋值时转换为平台字长。宽矩阵按总元素数防止偏移溢出。
    dtype = np.int32 if max(columns, rows * columns) <= _MAX_INT32 else np.intp
    if coo:
        _check_bounds(major, rows)
        # 只修改新数组，不改写调用者的坐标。
        flat = major.astype(dtype, copy=True)
        flat *= columns
    else:
        if (major[1:] < major[:-1]).any():
            raise ValueError("indptr 必须单调不减")
        counts = np.diff(major.astype(np.intp, copy=False))
        flat = np.repeat(np.arange(rows, dtype=dtype) * columns, counts)
    flat += minor.astype(dtype, copy=False)
    if (flat[1:] <= flat[:-1]).any() and np.unique(flat).size != flat.size:
        raise ValueError("稀疏矩阵包含重复坐标")
    return flat


def sparse_to_dense(
    sparse: Mapping[str, ArrayLike], mode: str = "coo", *, backend: str = "numpy"
) -> np.ndarray:
    """还原二维矩阵。可选 numba 加速有序索引，越界、重复坐标或无效指针会报错。"""
    mode = _mode(mode)
    coo = mode == "coo"
    first, second, values = ("row", "column", "value") if coo else ("indptr", "indices", "data")
    if not isinstance(sparse, Mapping):
        raise ValueError("sparse 必须是字段映射")
    try:
        rows, columns = _shape(sparse["shape"])
        major = _indices(sparse[first], first)
        minor = _indices(sparse[second], second)
        data = np.asarray(sparse[values])
    except KeyError as exc:
        raise ValueError(f"{mode.upper()} 缺少字段 {exc}") from exc
    if mode == "csc":
        rows, columns = columns, rows
    if data.ndim != 1 or data.dtype.kind not in "buifc":
        raise ValueError(f"{values} 必须是一维数值或布尔数组")
    if minor.size != data.size or (coo and major.size != data.size):
        raise ValueError("坐标与值的长度必须一致")
    if not coo and (major.size != rows + 1 or major[0] != 0 or major[-1] != data.size):
        raise ValueError("indptr 长度或首尾指针错误")

    if backend == "numba":
        from dlkit.utils._sparse_numba import scatter

        dense = scatter(major, minor, data, rows, columns, coo)
        if dense is not None:
            return dense.T if mode == "csc" else dense
    elif backend != "numpy":
        raise ValueError("backend 必须是 numpy 或 numba")

    flat = _offsets(major, minor, rows, columns, coo)
    dense = np.zeros((rows, columns), dtype=data.dtype)
    dense.ravel()[flat.astype(np.intp, copy=False)] = data
    return dense.T if mode == "csc" else dense
