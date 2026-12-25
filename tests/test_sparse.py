import unittest
from functools import partial
from importlib.util import find_spec

import numpy as np

from dlkit.utils import dense_to_sparse, sparse_to_dense


class SparseTest(unittest.TestCase):
    restore = staticmethod(sparse_to_dense)
    dense = np.array([[0, 3, 0, 2], [0, 0, 0, 0], [1, 4, 0, 0]], dtype=np.int32)

    def test_default_coo_and_unordered_input(self):
        coo = dense_to_sparse(self.dense)
        self.assertEqual(coo["shape"], (3, 4))
        np.testing.assert_array_equal(coo["row"], [0, 0, 2, 2])
        np.testing.assert_array_equal(coo["column"], [1, 3, 0, 1])
        np.testing.assert_array_equal(coo["value"], [3, 2, 1, 4])
        record = dict(shape=[3, 4], row=[2, 0, 2, 0], column=[0, 1, 1, 3], value=[1, 3, 4, 2])
        np.testing.assert_array_equal(self.restore(record), self.dense)

    def test_compressed_layouts(self):
        for mode, ptr, indices, data in (
            ("CSR", [0, 2, 2, 4], [1, 3, 0, 1], [3, 2, 1, 4]),
            ("CSC", [0, 1, 3, 3, 4], [2, 0, 2, 0], [1, 3, 4, 2]),
        ):
            with self.subTest(mode=mode):
                sparse = dense_to_sparse(self.dense, mode=mode)
                self.assertEqual(sparse["shape"], (3, 4))
                np.testing.assert_array_equal(sparse["indptr"], ptr)
                np.testing.assert_array_equal(sparse["indices"], indices)
                np.testing.assert_array_equal(sparse["data"], data)
                record = dict(shape=[3, 4], indptr=ptr, indices=indices, data=data)
                np.testing.assert_array_equal(self.restore(record, mode=mode), self.dense)

    def test_round_trip(self):
        for matrix in (
            self.dense, self.dense[:, ::-1], self.dense.astype(bool),
            np.array([[0, -1.25, np.nan]], dtype=np.float32),
            np.zeros((3, 5), dtype=np.int16), np.zeros((0, 4)), np.zeros((3, 0)), np.zeros((0, 0)),
        ):
            for mode in ("coo", "csr", "csc"):
                with self.subTest(mode=mode, shape=matrix.shape, dtype=matrix.dtype):
                    restored = self.restore(dense_to_sparse(matrix, mode), mode)
                    self.assertEqual(restored.dtype, matrix.dtype)
                    np.testing.assert_array_equal(restored, matrix)

    def test_block_boundaries(self):
        x = np.zeros((391, 513), dtype=np.float32)
        x[::127, -1] = -1
        x[126::127, 0] = 1
        x[-1, -1] = np.nan
        for matrix in (x, x.T, x[::-1, ::-1]):
            for mode in ("coo", "csr", "csc"):
                record = dense_to_sparse(matrix, mode)
                np.testing.assert_array_equal(self.restore(record, mode), matrix, strict=True)

    def test_missing_keys_and_backend(self):
        with self.assertRaises(ValueError):
            self.restore({"shape": (3, 4)})
        with self.assertRaises(ValueError):
            sparse_to_dense(dense_to_sparse(self.dense), backend="unknown")

    def test_unsorted_nonadjacent_duplicates(self):
        record = dict(shape=(3, 3), indptr=[0, 3, 3, 3], indices=[2, 0, 2], data=[1, 3, 4])
        for mode in ("csr", "csc"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.restore(record, mode)

    def test_empty_coordinates(self):
        record = dict(shape=[364, 615], row=[], column=[], value=[])
        np.testing.assert_array_equal(self.restore(record), np.zeros((364, 615)))

    def test_readonly_unsorted_indices(self):
        records = {
            "coo": dict(shape=(2, 3), row=[1, 0, 0], column=[1, 2, 0], value=[2, 1, 3]),
            "csr": dict(shape=(2, 3), indptr=[0, 2, 3], indices=[2, 0, 1], data=[1, 3, 2]),
            "csc": dict(shape=(3, 2), indptr=[0, 2, 3], indices=[2, 0, 1], data=[1, 3, 2]),
        }
        expected = np.array([[3, 0, 1], [0, 2, 0]])
        for mode, record in records.items():
            for dtype in (np.intp, np.uint64):
                arrays = {k: np.array(v, dtype=dtype) for k, v in record.items()}
                for arr in arrays.values():
                    arr.flags.writeable = False
                restored = self.restore(arrays, mode)
                np.testing.assert_array_equal(restored, expected.T if mode == "csc" else expected)

    def test_overflow_and_cross_row_aliases(self):
        record = dict(shape=(2, 3), row=[0], column=[0], value=[1])
        for change in (
            {"shape": (2, np.iinfo(np.intp).max)}, {"column": [3]}, {"row": [1], "column": [-1]},
            {"row": np.array([2**64 - 1], dtype=np.uint64)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.restore(record | change)

    def test_invalid_matrix_or_mode(self):
        for matrix in ([1, 2], np.zeros((1, 2, 3)), [["a"]]):
            with self.assertRaises(ValueError):
                dense_to_sparse(matrix)
        with self.assertRaises(ValueError):
            dense_to_sparse(self.dense, "lil")
        with self.assertRaises(ValueError):
            self.restore({}, "lil")

    def test_invalid_coo(self):
        record = dict(shape=[2, 3], row=[0, 1, 0], column=[1, 2, 0], value=[3, 2, 1])
        for change in (
            {"shape": [2]}, {"shape": [-2, 3]}, {"shape": [2.5, 3]},
            {"row": [-1, 1, 0]}, {"row": [0, 2, 0]}, {"column": [1, 3, 0]},
            {"column": [1, 2, 1]}, {"row": [0.1, 1, 0]}, {"value": [3, 2]},
            {"value": [[3, 2, 1]]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.restore(record | change)

    def test_invalid_compressed(self):
        for mode, shape in (("csr", [3, 4]), ("csc", [4, 3])):
            record = dict(shape=shape, indptr=[0, 2, 2, 3], indices=[1, 2, 0], data=[1, 2, 3])
            for change in (
                {"indptr": [0, 2, 3]}, {"indptr": [1, 2, 2, 3]}, {"indptr": [0, 2, 2, 4]},
                {"indptr": [0, 4, 2, 3]}, {"indptr": [0, -1, 2, 3]},
                {"indptr": [0, 2, 1, 3]}, {"indices": [1, 1, 0]}, {"indices": [1, 4, 0]},
                {"indices": [1, 2, -1]}, {"data": [1, 2]},
            ):
                with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                    self.restore(record | change, mode)


@unittest.skipUnless(find_spec("numba"), "可选加速需要 numba")
class NumbaSparseTest(SparseTest):
    restore = staticmethod(partial(sparse_to_dense, backend="numba"))
