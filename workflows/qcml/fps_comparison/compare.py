"""QCML A4. Run from a directory containing the input arrays and distance.so."""
import ctypes as ct
import csv
import sys
from pathlib import Path
import numpy as np


def inputs():
    def load(name):
        return np.load(name + '.npy', mmap_mode='r', allow_pickle=False)
    a, c, order, ids = map(load, ['madcore_scaled', 'candidates', 'ckpt_k19', 'cand_index'])
    assert a.shape == (2**24, 512) and c.shape == (114391, 512)
    assert all(t.dtype == np.float32 and t.flags.c_contiguous for t in (a, c))
    assert order.shape == (2**19,) and order.dtype == np.int64 and order.flags.c_contiguous
    assert order[0] == order.min() == 0 and order.max() < len(a)+len(c)
    assert len(np.unique(order)) == len(order) and len(np.unique(ids)) == len(c)
    assert (order >= len(a)).sum() == 145 and (order < len(order)).sum() == 524091
    return a, c, order


def run(gpu, a, c, order, count, path):
    assert count <= len(a)+len(c) and (order is None or count <= len(order))
    fn = ct.CDLL('./distance.so').compare
    fn.restype = None
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
                   ct.c_void_p, ct.c_int, ct.c_char_p]
    fn(gpu, a.ctypes.data, len(a), c.ctypes.data, len(c),
       None if order is None else order.ctypes.data, count, path.encode())


def reference(x, order, count):
    # Independent float64 reference for small arrays.
    x = x.astype(np.float64)
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    ids = []
    for i in range(count):
        idx = order[i] if order is not None else (np.argmax(near) if i else 0)
        ids.append(idx)
        near = distances[ids].min(axis=0)
        sep = distances[np.ix_(ids, ids)]
        np.fill_diagonal(sep, np.inf)
        yield i+1, idx, sep.min(), near.max()


def test(gpu=None):
    x = np.random.default_rng(42).normal(size=(48, 512)).astype('f4')
    for order in [None, np.arange(16, dtype='i8')]:
        ref = np.array(list(reference(x, order, 16)))
        if order is None:
            np.testing.assert_allclose(ref[1:, 2], ref[:-1, 3])
        if gpu is not None:
            name = f'test-{gpu}.csv'
            run(gpu, x[:32], x[32:], order, 16, name)
            actual = np.loadtxt(name, delimiter=',', skiprows=1)
            np.testing.assert_array_equal(actual[:, :2], ref[:, :2])
            np.testing.assert_allclose(actual[:, 2:], ref[:, 2:], rtol=2e-6)
    print('Reference checks passed', gpu, flush=True)


def summarize(fresh, accreted, na, target):
    nmax = min(len(fresh), len(accreted))
    with open(target, 'w') as f:
        w = csv.writer(f)
        w.writerow(['n','old_in_fps','old_in_accretion','common','qcml_fps',
                    'qcml_accretion','sep_fps','cov_fps','sep_accretion','cov_accretion'])
        for k in range(1, nmax.bit_length()):
            for n in (2**k, 3*2**(k-1)):
                if n > nmax:
                    continue
                i = fresh[:n,1].astype(int)
                j = accreted[:n,1].astype(int)
                w.writerow([n, (i<n).sum(), (j<n).sum(), np.intersect1d(i,j).size,
                            (i>=na).sum(), (j>=na).sum(), *fresh[n-1,2:], *accreted[n-1,2:]])


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'test':
        test()
    elif mode == 'summary':
        a, c, order = inputs()
        fresh, acc = [np.loadtxt(name+'.csv', delimiter=',', skiprows=1)
                      for name in ['fresh','replay']]
        for result in [fresh, acc]:
            assert result[0,1] == 0 and len(np.unique(result[:,1])) == len(result)
            assert np.all(np.diff(result[:,3]) <= 0)
        np.testing.assert_array_equal(acc[:,1], order[:len(acc)])
        np.testing.assert_allclose(fresh[1:,2], fresh[:-1,3], rtol=2e-6)
        summarize(fresh, acc, len(a), 'comparison.csv')
    else:
        assert mode in ('fresh','replay')
        gpu = int(sys.argv[2])
        test(gpu)
        a, c, order = inputs()
        run(gpu, a, c, order if mode == 'replay' else None, int(sys.argv[3]), mode+'.csv')
