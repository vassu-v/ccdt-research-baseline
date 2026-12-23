"""Numpy mirror of the core math in scripts/e1_lib.py (RHT, Hessian rotation, GPTQ with
static groups, asymmetric INT quantizer). Torch is not available in the authoring sandbox,
so this checks the ALGORITHM, line by line in the same structure, not the torch code itself.
Run: python3 scripts/tests/check_e1_math_numpy.py
"""
import numpy as np

rng = np.random.default_rng(0)

def had(b):
    h = np.ones((1, 1))
    while h.shape[0] < b:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(b)

def block_size(n, cap):
    b = 1
    while n % (2 * b) == 0 and 2 * b <= cap:
        b *= 2
    return b

class RHT:
    def __init__(self, n, cap, seed):
        r = np.random.default_rng(seed)
        self.n, self.b = n, block_size(n, cap)
        self.s = r.integers(0, 2, n) * 2 - 1.0
    def blockmul(self, M):
        r = M.shape[0]
        return (M.reshape(r, self.n // self.b, self.b) @ had(self.b)).reshape(r, self.n)
    def right(self, M): return self.blockmul(M * self.s)
    def right_T(self, M): return self.blockmul(M) * self.s
    def dense(self):
        B = np.kron(np.eye(self.n // self.b), had(self.b))
        return np.diag(self.s) @ B

def params(x, bits, mse=True, grid=20, maxshrink=0.75):
    maxq = 2 ** bits - 1
    xmin = np.minimum(x.min(1, keepdims=True), 0); xmax = np.maximum(x.max(1, keepdims=True), 0)
    tie = (xmin == 0) & (xmax == 0); xmin[tie] = -1; xmax[tie] = 1
    def p(lo, hi):
        s = (hi - lo) / maxq; z = np.clip(np.round(-lo / s), 0, maxq); return s, z
    bs, bz = p(xmin, xmax)
    if mse:
        be = np.full_like(xmin, np.inf)
        for i in range(grid):
            f = 1 - maxshrink * i / (grid - 1)
            s, z = p(f * xmin, f * xmax)
            q = s * (np.clip(np.round(x / s) + z, 0, maxq) - z)
            e = ((q - x) ** 2).sum(1, keepdims=True)
            better = e < be; be = np.where(better, e, be)
            bs = np.where(better, s, bs); bz = np.where(better, z, bz)
    return bs, bz

def quant(x, s, z, bits):
    maxq = 2 ** bits - 1
    return s * (np.clip(np.round(x / s) + z, 0, maxq) - z)

def rtn(W, bits, g):
    Q = np.empty_like(W)
    for c in range(0, W.shape[1], g):
        s, z = params(W[:, c:c + g], bits); Q[:, c:c + g] = quant(W[:, c:c + g], s, z, bits)
    return Q

def gptq(W, H, bits, g, act_order=True, damp=0.01, block=32):
    W = W.copy(); H = H.copy(); cols = W.shape[1]
    static = [params(W[:, c:c + g], bits) for c in range(0, cols, g)] if act_order else None
    if act_order:
        perm = np.argsort(-np.diag(H)); W = W[:, perm]; H = H[perm][:, perm]; inv = np.argsort(perm)
    H = H + damp * np.mean(np.diag(H)) * np.eye(cols)
    Hinv = np.linalg.inv(H)
    U = np.linalg.cholesky(Hinv).T          # upper Cholesky of H^-1
    Q = np.zeros_like(W); cur = None
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].copy(); E1 = np.zeros_like(W1); Hi1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i; w = W1[:, i]; d = Hi1[i, i]
            if act_order:
                cur = static[perm[col] // g]
            elif col % g == 0:
                ahead = np.concatenate([W1[:, i:], W[:, i2:]], 1)[:, :g]; cur = params(ahead, bits)
            q = quant(w[:, None], cur[0], cur[1], bits)[:, 0]
            Q[:, col] = q; err = (w - q) / d
            W1[:, i:] -= np.outer(err, Hi1[i, i:]); E1[:, i] = err
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q[:, inv] if act_order else Q

def obj(W, Q, H): D = W - Q; return np.trace(D @ H @ D.T)

rows, cols, g = 96, 256, 64
X = rng.standard_normal((4096, cols)) @ (np.eye(cols) + 0.3 * rng.standard_normal((cols, cols)))
X[:, :4] *= 20                                   # outlier input channels
H = X.T @ X / X.shape[0]
W = rng.standard_normal((rows, cols)) * 0.02; W[:, 5] *= 15   # an outlier weight column

rin, rout = RHT(cols, 512, 1), RHT(rows, 512, 2)
V, Uo = rin.dense(), rout.dense()
assert np.allclose(V.T @ V, np.eye(cols)), "V not orthogonal"
assert np.allclose(rin.right(W), W @ V) and np.allclose(rin.right_T(W), W @ V.T)
A = rin.right(H); assert np.allclose(rin.right(A.T), V.T @ H @ V), "rotate_hessian mismatch"
Wr = rout.blockmul((rout.s[:, None] * W).T).T; assert np.allclose(Wr, Uo.T @ W), "U^T W mismatch"
back = rout.s[:, None] * rout.blockmul(Wr.T).T; assert np.allclose(back, W), "U (U^T W) != W"
print("rotation identities: ok")

for bits in (2, 3):
    q_rtn = rtn(W, bits, g); q_g = gptq(W, H, bits, g, act_order=True); q_g0 = gptq(W, H, bits, g, act_order=False)
    Wrr = rin.right(Wr); Hr = V.T @ H @ V
    Qr = gptq(Wrr, Hr, bits, g, act_order=True)
    Weff = rout.s[:, None] * rout.blockmul(rin.right_T(Qr).T).T
    assert np.isclose(obj(Wrr, Qr, Hr), obj(W, Weff, H), rtol=1e-6), "objective not basis invariant"
    print(f"INT{bits} g{g} layer objective  RTN {obj(W,q_rtn,H):.4f} | GPTQ {obj(W,q_g0,H):.4f} | "
          f"GPTQ act-order(static) {obj(W,q_g,H):.4f} | Hadamard+GPTQ {obj(W,Weff,H):.4f}")
    assert obj(W, q_g, H) < obj(W, q_rtn, H) and obj(W, q_g0, H) < obj(W, q_rtn, H)
print("all checks passed")
