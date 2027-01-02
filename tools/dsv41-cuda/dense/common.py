"""What the dense tests share: a small CUDA driver binding, the argument structs, the packs' tensors, an independent CPU decode."""
import ctypes as C, functools, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda  # noqa: E402

F16, BF16, F32 = 0, 1, 2
u64 = C.c_uint64
_t = cuda.structs(cuda.ROOT / "zig/kernels/hip/dsv41/abi.h", cuda.CARD / "dense.h")
GArgs, RArgs, PairArgs, RLayer = (_t[n] for n in ("tf_ds_exl3_gargs", "tf_ds_exl3_rargs", "tf_ds_card_pair_args", "tf_ds_exl3_rlayer"))
assert C.sizeof(GArgs) == 1424 and C.sizeof(RArgs) == 392


class Cuda:
    """../cuda.py by plain addresses: a launch's arguments point into the middle of buffers here."""
    ck, sync = staticmethod(cuda.ck), staticmethod(cuda.sync)

    def alloc(self, n):
        p = u64()
        cuda.ck(cuda._l.cuMemAlloc_v2(C.byref(p), C.c_size_t(n)), "alloc")
        return p.value

    def free(self, p):
        cuda.ck(cuda._l.cuMemFree_v2(u64(p)), "free")

    def put(self, p, a):
        a = np.ascontiguousarray(a)
        cuda.ck(cuda._l.cuMemcpyHtoD_v2(u64(p), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)), "up")

    def up(self, a):
        p = self.alloc(a.nbytes)
        self.put(p, a)
        return p

    def get(self, p, shape, dtype):
        a = np.empty(shape, dtype)
        cuda.sync()
        cuda.ck(cuda._l.cuMemcpyDtoH_v2(a.ctypes.data_as(C.c_void_p), u64(p), C.c_size_t(a.nbytes)), "down")
        return a

    def fill(self, p, byte, n):
        cuda.ck(cuda._l.cuMemsetD8_v2(u64(p), C.c_ubyte(byte), C.c_size_t(n)), "fill")


def sk_of(K, N):  # dense.h tf_ds_card_dense_sk
    sk, nb, kt = 1, N // 128, K // 16
    while sk < 16:
        n = 2 * sk
        if kt % n or not (kt // n >= 16 and nb * n <= 2048 or kt // n >= 8 and n <= 8 and nb * n <= 256):
            break
        sk = n
    return sk


# ---- the packs ----------------------------------------------------------------------------------------------------
class Pack:
    def __init__(self):
        self.w = cuda.Weights(0), cuda.Weights(1)

    def find(self, r, name, part):
        return next((k for k in self.w[r].ix if k.startswith(name + "|") and k.endswith("|" + part)), None)

    def linear(self, name, whole=True, rank=0):
        """(trellis int16 [K/16, N/16, 8 K2], suh, svh); whole: a split tensor's two rank halves joined again."""
        k = self.find(rank, name, "tr")
        p = [[self.w[r](self.find(r, name, q)) for q in ("tr", "suh", "svh")] for r in ((0, 1) if whole and self.find(1, name, "tr") and self.find(0, name, "tr") else (rank,))]
        if len(p) == 1:
            return p[0]
        (t0, u0, v0), (t1, u1, v1) = p
        if k.split("|")[1] != "None":       # columns split: one suh
            assert np.array_equal(u0, u1), name
            return [np.concatenate([t0, t1], 1), u0, np.concatenate([v0, v1])]
        assert np.array_equal(v0, v1), name  # rows split: one svh
        return [np.concatenate([t0, t1], 0), np.concatenate([u0, u1]), v0]


def strips(tr):
    kt, nt, w = tr.shape
    return np.ascontiguousarray(tr.reshape(kt, nt // 8, 8, w).transpose(1, 0, 2, 3))


# ---- the CPU reference: written from the format's definition alone (bit string, window, table), sharing no code with the kernels
@functools.lru_cache
def codebook():
    """fp16 of every state by exact integers: (1774 h - 2721792) 2^-18, h = 1024 + the bytes of s * 0x83DCD12D."""
    out = np.empty(65536, np.float16)
    for s in range(65536):
        x = s * 0x83DCD12D % (1 << 32)
        h = 1024 + sum(x.to_bytes(4, "little"))
        out[s] = np.float16((1774 * h - 2721792) / 262144.0)  # exact in float64: one rounding
    return out


def decode(tr):
    """W [K, N] fp16 of a trellis: each window cut from the tile's bytes in stream order (MSB first in a 32-bit word)."""
    kt, nt, w16 = tr.shape
    k2 = w16 // 8
    assert k2 % 2 == 0
    nbits = 128 * k2
    by = np.asfortranarray(tr.reshape(kt * nt, w16).view(np.uint32).byteswap().view(np.uint8))
    table, W = codebook(), np.empty((kt * nt, 16, 16), np.float16)
    for p in range(256):
        first = ((p + 1) * k2 // 2 - 16) % nbits
        b0, b1, b2 = (by[:, (first // 8 + i) % (nbits // 8)].astype(np.uint32) for i in range(3))
        s = (b0 << 16 | b1 << 8 | b2) >> (8 - first % 8) & 0xFFFF
        lane, j = divmod(p, 8)
        W[:, 2 * (lane % 4) + j % 2 + 8 * (j // 2 % 2), lane // 4 + 8 * (j // 4)] = table[s]
    return W.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)


H = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(128)] for i in range(128)]) / np.sqrt(128)


def had(x):
    s = x.shape
    return (x.reshape(-1, 128) @ H).reshape(s)


def exact(x, W, suh, svh):
    """y in float64: no rounding anywhere but float64's."""
    return had(had(x.astype(np.float64) * suh.astype(np.float64)) @ W.astype(np.float64)) * svh.astype(np.float64)


def bf16_bits(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_val(b):
    return (np.asarray(b, np.uint32) << 16).view(np.float32)


def val(a, dt):
    return bf16_val(a) if dt == BF16 else a.astype(np.float32)


NP = {F16: np.float16, BF16: np.uint16, F32: np.float32}


class Kit:
    def __init__(self, cu, fatbin):
        self.cu, self.m = cu, cuda.Module(fatbin)
        self.rot = self.m.fn("tf_ds_card_rot_many")
        self.lin = {k: self.m.fn(f"tf_ds_card_glinear_k{k}") for k in (8, 10, 12, 16)}
        self.pair = {k: self.m.fn(f"tf_ds_card_glinear_pair_k{k}") for k in (10, 12)}

    def rot_many(self, M, layers):
        a, warps = RArgs(), 0
        a.M, a.n = M, len(layers)
        for i, (x, ldx, dt, suh, xh, K) in enumerate(layers):
            a.l[i] = RLayer(x, suh, xh, ldx, dt, K, warps, 0)
            warps += M * (K // 128)
        cuda.launch(self.rot, ((warps + 3) // 4,), 128, [a])

    def glinear(self, k2, M, layers, z, discard=1, ctl=None):
        """layers: dicts of GLayer fields (xh T svh y counters K N y_dtype; ldx ldy SK and the folds optional)."""
        a, grid = GArgs() if ctl is None else PairArgs(), 0
        a.M, a.n, a.discard = M, len(layers), discard
        for i, d in enumerate(layers):
            l = a.l[i]
            for k, v in d.items():
                setattr(l, k, v)
            l.SK = d.get("SK") or sk_of(l.K, l.N)
            l.ldx, l.ldy = d.get("ldx", l.K), d.get("ldy", l.N)
            l.stride_k, l.stride_nb, l.first = 32 * k2, l.K // 16 * 32 * k2, grid
            grid += l.N // 128 * l.SK
            if l.SK > 1:
                l.Z = z
                z += l.SK * M * l.N * 4
        if ctl is None:
            cuda.launch(self.lin[k2], (grid,), 128, [a], M * 512)
        else:
            cuda.launch(self.pair[k2], (grid,), 128, [a, ctl], M * 512)


def rows_of(rng, M, K):
    """bf16 rows like a normed hidden state: gaussian, each row its own scale, a few large coordinates."""
    x = rng.standard_normal((M, K)) * np.exp(rng.standard_normal((M, 1)) * 0.5)
    x[:, rng.integers(0, K, 6)] *= 25
    return bf16_bits(x.astype(np.float32))
