"""用合成矩阵对比 dlkit 和 SciPy，输出逐轮耗时与汇总。"""

import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import timeit
import tracemalloc
from datetime import datetime
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy
from scipy.sparse import coo_array, csc_array, csr_array

from dlkit.utils import sparse as kit

SEED = 41
ROUNDS = 12
POOL = 4
MEM_RUNS = 7
FORMATS = {"coo": coo_array, "csr": csr_array, "csc": csc_array}


def samples(width, nnz, dtype):
    rng = np.random.default_rng([SEED, width, nnz])
    matrices = []
    for _ in range(POOL):
        x = np.zeros((364, width), dtype=dtype)
        positions = rng.choice(x.size, size=nnz, replace=False)
        x.flat[positions] = rng.integers(1, 11, size=nnz)
        matrices.append(x)
    return matrices


def wrap(record, mode, cls):
    if mode == "coo":
        args = (record["value"], (record["row"], record["column"]))
    else:
        args = (record["data"], record["indices"], record["indptr"])
    return cls(args, shape=record["shape"], copy=False)


def payload(result):
    if isinstance(result, np.ndarray):
        return result.nbytes
    if isinstance(result, dict):
        return sum(v.nbytes for v in result.values() if isinstance(v, np.ndarray))
    if result.format == "coo":
        return result.data.nbytes + result.row.nbytes + result.col.nbytes
    return result.data.nbytes + result.indptr.nbytes + result.indices.nbytes


def peak_memory(call, inputs):
    peaks = []
    for i in range(MEM_RUNS):
        x = inputs[i % POOL]
        tracemalloc.start()
        result = call(x)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
        size = payload(result)
        del result
    return size, median(peaks)


def compare(case, jobs, rng, timings):
    # 每轮交替顺序，奇偶各半。每个任务遍历相同的一组矩阵，结果立即释放。
    timers = {}
    for name, (call, inputs) in jobs.items():
        timers[name] = timeit.Timer("for x in inputs: call(x)", globals=dict(call=call, inputs=inputs))
    runs = [timer.timeit(2) / 2 for timer in timers.values()]
    loops = max(2, round(0.012 / max(runs)))
    order = list(jobs)
    rng.shuffle(order)
    times = {key: [] for key in jobs}
    for i in range(ROUNDS):
        order.reverse()
        for name in order:
            us = timers[name].timeit(loops) * 1e6 / (loops * POOL)
            times[name].append(us)
            timings.append(dict(**case, implementation=name, round=i + 1,
                                calls=loops * POOL, us_per_call=us))
    row = dict(case)
    for name, (call, inputs) in jobs.items():
        size, peak = peak_memory(call, inputs)
        row[name + "_us"] = median(times[name])
        row[name + "_p25_us"], row[name + "_p75_us"] = np.percentile(times[name], [25, 75])
        row[name + "_output_bytes"] = size
        row[name + "_peak_bytes"] = peak
    assert row["dlkit_output_bytes"] == row["scipy_output_bytes"]
    row["time_ratio_dlkit_scipy"] = row["dlkit_us"] / row["scipy_us"]
    row["peak_ratio_dlkit_scipy"] = row["dlkit_peak_bytes"] / row["scipy_peak_bytes"]
    return row


def benchmark(matrices, mode, rng, timings, backend):
    cls = FORMATS[mode]
    def restore(record):
        return kit.sparse_to_dense(record, mode, backend=backend)

    records = [kit.dense_to_sparse(x, mode) for x in matrices]
    objects = [cls(x) for x in matrices]
    fields = (("row", "row"), ("column", "col"), ("value", "data")) if mode == "coo" else (
        ("indptr", "indptr"), ("indices", "indices"), ("data", "data"))
    for x, record, obj in zip(matrices, records, objects):
        assert record["shape"] == obj.shape == x.shape
        for key, attr in fields:
            np.testing.assert_array_equal(record[key], getattr(obj, attr), strict=True)
        for restored in (restore(record), obj.toarray(), wrap(record, mode, cls).toarray()):
            np.testing.assert_array_equal(restored, x, strict=True)
    nnz = int(np.count_nonzero(x))
    case = dict(rows=x.shape[0], cols=x.shape[1], dtype=x.dtype.name,
                nnz=nnz, density=nnz / x.size, mode=mode)
    directions = {
        "dense_to_sparse": dict(dlkit=(lambda a: kit.dense_to_sparse(a, mode), matrices),
                                scipy=(cls, matrices)),
        "sparse_to_dense": dict(dlkit=(restore, records),
                                scipy=(lambda a: a.toarray(), objects)),
        "dict_to_dense": dict(dlkit=(restore, records),
                              scipy=(lambda a: wrap(a, mode, cls).toarray(), records)),
    }
    for direction, jobs in directions.items():
        yield compare(dict(**case, direction=direction), jobs, rng, timings)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="新建结果目录")
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(started=datetime.now().astimezone().isoformat(), python=platform.python_version(),
                    platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                    sparse_sha256=hashlib.sha256(Path(kit.__file__).read_bytes()).hexdigest(),
                    seed=SEED, rounds=ROUNDS, pool=POOL, memory_runs=MEM_RUNS, backend=args.backend)
    if args.backend == "numba":
        import numba
        metadata["numba"] = numba.__version__
        source = Path(kit.__file__).with_name("_sparse_numba.py")
        metadata["numba_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    rng = random.Random(SEED)
    cases = [(width, round(width * 364 * ratio)) for width in (1047, 615)
             for ratio in (0.001, 0.02, 0.10)] + [(1047, 7280)]
    configs = [(width, nnz, dtype) for width, nnz in cases for dtype in (np.float32, np.int32)]
    rng.shuffle(configs)
    rows, timings = [], []
    for width, nnz, dtype in configs:
        matrices = samples(width, nnz, dtype)
        for mode in rng.sample(list(FORMATS), len(FORMATS)):
            rows.extend(benchmark(matrices, mode, rng, timings, args.backend))
        print(width, nnz, dtype.__name__, "OK", flush=True)
    write_csv(out / "summary.csv", rows)
    write_csv(out / "timings.csv", timings)
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
