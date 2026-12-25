import gzip
import pickle
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from dlkit.utils import read_pickle, write_pickle


class PickleIOTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "samples.pkl"

    def test_plain_stream(self):
        records = [(0,), None, [1, 2], {"id": 3}]
        self.assertEqual(write_pickle(self.path, iter(records)), len(records))
        self.assertEqual(self.path.read_bytes(), b"".join(pickle.dumps(x, 5) for x in records))
        self.assertEqual(list(read_pickle(self.path)), records)
        with self.assertRaises(FileExistsError):
            write_pickle(self.path, [])
        with self.path.open("rb") as stream:
            self.assertEqual(pickle.load(stream), records[0])
            self.assertEqual(list(read_pickle(stream)), records[1:])
            self.assertFalse(stream.closed)

    def test_empty_and_truncated(self):
        self.assertEqual(write_pickle(self.path, []), 0)
        self.assertEqual(list(read_pickle(self.path)), [])
        self.path.write_bytes(b"\x80\x05")
        with self.assertRaises(EOFError):
            list(read_pickle(self.path))

    def test_failed_write(self):
        def broken():
            yield (0,)
            raise ValueError("source failed")

        with self.assertRaises(ValueError):
            write_pickle(self.path, broken())
        self.assertFalse(self.path.exists())

    def test_gzip_stream(self):
        records = [(0,), (1,), None]
        self.assertEqual(write_pickle(self.path, iter(records), compresslevel=1), 3)
        data = self.path.read_bytes()
        self.assertEqual(gzip.decompress(data), b"".join(pickle.dumps(x, 5) for x in records))
        self.assertEqual(list(read_pickle(self.path)), records)
        with self.path.open("rb") as stream:
            self.assertEqual(list(read_pickle(stream)), records)
            self.assertFalse(stream.closed)
        self.path.write_bytes(data[:-4])
        with self.assertRaises(EOFError):
            list(read_pickle(self.path))

    def test_empty_gzip(self):
        self.assertEqual(write_pickle(self.path, [], compresslevel=1), 0)
        self.assertEqual(list(read_pickle(self.path)), [])

    def test_compression_levels(self):
        rows = [(1,), (2,)]
        write_pickle(self.path, rows, compresslevel=None)
        self.assertEqual(self.path.read_bytes(), b"".join(pickle.dumps(x, 5) for x in rows))
        for level in range(10):
            with self.subTest(level=level), patch("gzip.open", wraps=gzip.open) as opener:
                path = self.path.with_suffix(f".{level}.gz")
                write_pickle(path, rows, compresslevel=level)
                opener.assert_called_once_with(path, "xb", compresslevel=level)
                self.assertEqual(list(read_pickle(path)), rows)

    def test_invalid_level_creates_no_file(self):
        for level in (-1, 10, True, False, 1.5, "3"):
            with self.subTest(level=level):
                error = ValueError if type(level) is int else TypeError
                with self.assertRaises(error):
                    write_pickle(self.path, [], compresslevel=level)
                self.assertFalse(self.path.exists())
