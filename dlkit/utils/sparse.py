"""二维 NumPy 矩阵与 COO、CSR、CSC 字典之间的转换。"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike


def _mode(mode: str) -> str:
    if not isinstance(mode, str) or mode.lower() not in ("coo", "csr", "csc"):
        raise ValueError("mode 必须是 COO、CSR 或 CSC")
    return mode.lower()


def _indices(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    # JSON 中的空列表没有元素类型，NumPy 默认推断为 float64。
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{name} 必须是一维整数数组")
    array = array.astype(np.intp, copy=False)
    if np.any(array < 0):
        raise ValueError(f"{name} 超出非负索引范围")
    return array


def dense_to_sparse(dense: ArrayLike, mode: str = "coo") -> dict:
    """只存储非零元素。COO 返回 shape/row/column/value，CSR、CSC 返回 shape/indptr/indices/data。"""
    mode = _mode(mode)
    matrix = np.asarray(dense)
    if matrix.ndim != 2 or matrix.dtype.kind not in "buifc":
        raise ValueError("dense 必须是二维数值或布尔矩阵")

    # nonzero 按行遍历，对转置视图按行压缩即为原矩阵的 CSC。
    view = matrix.T if mode == "csc" else matrix
    major, minor = np.nonzero(view)
    data = view[major, minor]
    index_type = np.int32 if max(*matrix.shape, data.size) <= np.iinfo(np.int32).max else np.int64
    indices = minor.astype(index_type, copy=False)
    if mode == "coo":
        return dict(shape=matrix.shape, row=major.astype(index_type, copy=False), column=indices, value=data)

    indptr = np.empty(view.shape[0] + 1, dtype=index_type)
    indptr[0] = 0
    np.cumsum(np.bincount(major, minlength=view.shape[0]), out=indptr[1:])
    return dict(shape=matrix.shape, indptr=indptr, indices=indices, data=data)


def sparse_to_dense(sparse: Mapping[str, ArrayLike], mode: str = "coo") -> np.ndarray:
    """按指定模式还原二维矩阵，保留值数组的 dtype。越界、重复坐标或无效指针会报错。"""
    mode = _mode(mode)
    fields = ("row", "column", "value") if mode == "coo" else ("indptr", "indices", "data")
    if not isinstance(sparse, Mapping) or not all(key in sparse for key in ("shape", *fields)):
        raise ValueError(f"{mode.upper()} 需要 shape 和 {', '.join(fields)} 字段")
    shape = _indices(sparse["shape"], "shape")
    if shape.size != 2:
        raise ValueError("shape 必须包含两个维度")
    rows, columns = map(int, shape)
    data = np.asarray(sparse[fields[2]])
    if data.ndim != 1 or data.dtype.kind not in "buifc":
        raise ValueError(f"{fields[2]} 必须是一维数值或布尔数组")

    if mode == "coo":
        major = _indices(sparse["row"], "row")
        minor = _indices(sparse["column"], "column")
        if major.size != data.size or minor.size != data.size:
            raise ValueError("row、column、value 长度必须一致")
    else:
        if mode == "csc":
            rows, columns = columns, rows
        indptr = _indices(sparse["indptr"], "indptr")
        minor = _indices(sparse["indices"], "indices")
        if minor.size != data.size:
            raise ValueError("indices 和 data 长度必须一致")
        if indptr.size != rows + 1 or indptr[0] != 0 or indptr[-1] != data.size:
            raise ValueError("indptr 长度或首尾指针错误")
        counts = np.diff(indptr)
        if np.any(counts < 0):
            raise ValueError("indptr 必须单调不减")
        major = np.repeat(np.arange(rows), counts)

    # ravel_multi_index 默认检查坐标边界。已按顺序编码的输入无需排序去重。
    flat = np.ravel_multi_index((major, minor), (rows, columns))
    if np.any(flat[1:] <= flat[:-1]) and np.unique(flat).size != flat.size:
        raise ValueError("稀疏矩阵包含重复坐标")
    dense = np.zeros((rows, columns), dtype=data.dtype)
    dense.ravel()[flat] = data
    return dense.T if mode == "csc" else dense
