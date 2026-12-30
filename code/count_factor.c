/* Messages of a group whose number of devices in alarm is measured, and their vector-Jacobian product.
 * For a group of D devices with independent beliefs p[j] = P(x_j = 1) and a likelihood g[c] = p(measurement | c devices in alarm),
 *     msg[j] = log p(measurement | x_j = 1) - log p(measurement | x_j = 0)
 * is a sum over all 2^(D-1) states of the other devices.  A forward and a backward pass over the running count give it in O(D^2).
 * Groups smaller than D are padded with p = 0, which leaves the result exact.  Sixteen groups are processed side by side.
 * Layout: p, msg, wt, dp are [n][D]; g, dg are [n][D+1].
 * Build: gcc -O3 -march=native -ffast-math -shared -fPIC count_factor.c -o count_factor.so -lm                                      */
#include <string.h>
#include <math.h>
#ifdef __SSE__
#include <xmmintrin.h>
#define FLUSH unsigned csr_ = _mm_getcsr(); _mm_setcsr(csr_ | 0x8040)   /* denormals to zero: beliefs near 0 or 1 would slow the sweep tenfold */
#define RESTORE _mm_setcsr(csr_)
#else
#define FLUSH
#define RESTORE
#endif
#define W 16
#define DX 40
typedef float V __attribute__((vector_size(64)));
#define ALL(x) ((V){0} + (x))

typedef struct { V p[DX], al[DX][DX + 1], be[DX + 1][DX + 2], sc[DX + 1], mx; } Tab;

static void load(Tab *t, const float *p, const float *g, int D, int n) {
    for (int j = 0; j < D; j++) { V v = {0}; for (int w = 0; w < n; w++) v[w] = p[w * D + j]; t->p[j] = v; }
    V m = ALL(1e-30f);
    for (int c = 0; c <= D; c++) { V v = ALL(1.f); for (int w = 0; w < n; w++) v[w] = g[w * (D + 1) + c]; t->be[D][c] = v; m += v; }
    t->mx = m; m = 1.f / m; for (int c = 0; c <= D; c++) t->be[D][c] *= m;
    t->al[0][0] = ALL(1.f);
    for (int j = 0; j + 1 < D; j++) {                                      /* al[j][c] = P(c of the first j devices are in alarm), c <= j */
        const V *restrict a = t->al[j]; V *restrict b = t->al[j + 1], q = t->p[j];
        b[0] = a[0] * (1.f - q); for (int c = 1; c <= j; c++) b[c] = a[c] + (a[c - 1] - a[c]) * q; b[j + 1] = a[j] * q;
    }
    for (int j = D - 1; j >= 1; j--) {                                     /* be[j][c] = p(measurement | c in alarm before device j), c <= j, scaled */
        const V *restrict a = t->be[j + 1]; V *restrict b = t->be[j], q = t->p[j], m = ALL(1e-30f);
        for (int c = 0; c <= j; c++) { V v = a[c] + (a[c + 1] - a[c]) * q; b[c] = v; m += v; }
        t->sc[j] = m = 1.f / m; for (int c = 0; c <= j; c++) b[c] *= m;
    }
}

static inline void split(const Tab *t, int j, V *u1, V *u0) {
    const V *a = t->al[j], *b = t->be[j + 1]; V x = ALL(1e-30f), y = x;
    for (int c = 0; c <= j; c++) { x += a[c] * b[c + 1]; y += a[c] * b[c]; }
    *u1 = x; *u0 = y;
}

void count_msg(const float *p, const float *g, int n, int D, float *msg) {
    static __thread Tab t; V u1, u0; FLUSH;
    for (int o = 0; o < n; o += W) {
        int k = n - o < W ? n - o : W; load(&t, p + (long)o * D, g + (long)o * (D + 1), D, k);
        for (int j = 0; j < D; j++) { split(&t, j, &u1, &u0); u1 /= u0; float r[W]; for (int w = 0; w < W; w++) r[w] = logf(u1[w]); for (int w = 0; w < k; w++) msg[(long)(o + w) * D + j] = r[w]; }
    }
    RESTORE;
}

void count_vjp(const float *p, const float *g, int n, int D, const float *wt, float *dp, float *dg) {
    static __thread Tab t; static __thread V aa[DX + 1][DX + 2], bb[DX + 1][DX + 2], G[DX]; FLUSH;
    for (int o = 0; o < n; o += W) {
        int k = n - o < W ? n - o : W; load(&t, p + (long)o * D, g + (long)o * (D + 1), D, k);
        for (int j = 0; j <= D; j++) { memset(aa[j], 0, sizeof(V) * (j + 2)); memset(bb[j], 0, sizeof(V) * (j + 2)); }
        for (int j = 0; j < D; j++) {
            V x = {0}, u1, u0; for (int w = 0; w < k; w++) x[w] = wt[(long)(o + w) * D + j];
            split(&t, j, &u1, &u0); u1 = x / u1; u0 = -x / u0;
            const V *restrict a = t.al[j], *restrict b = t.be[j + 1]; V *restrict A = aa[j], *restrict B = bb[j + 1];
            for (int c = 0; c <= j; c++) { A[c] += u1 * b[c + 1] + u0 * b[c]; B[c] += u0 * a[c] + (c ? u1 * a[c - 1] : ALL(0.f)); }
            B[j + 1] += u1 * a[j];
        }
        for (int j = D - 1; j >= 0; j--) {                                 /* reverse of the forward table */
            V *restrict A = aa[j], *restrict N = aa[j + 1], q = t.p[j], s = {0}; const V *restrict a = t.al[j];
            if (j < D - 1) for (int c = 0; c <= j; c++) { V df = N[c + 1] - N[c]; s += a[c] * df; A[c] += N[c] + df * q; }
            G[j] = s;
        }
        for (int j = 1; j < D; j++) {                                      /* reverse of the backward table */
            V *restrict Bj = bb[j], *restrict N = bb[j + 1], q = t.p[j], s = {0}, sc = t.sc[j], last = {0}; const V *restrict b = t.be[j + 1];
            for (int c = 0; c <= j; c++) { V v = Bj[c] * sc; s += v * (b[c + 1] - b[c]); N[c] += v - v * q + last; last = v * q; }
            N[j + 1] += last; G[j] += s;
        }
        V m = 1.f / t.mx;
        for (int w = 0; w < k; w++) for (int j = 0; j < D; j++) dp[(long)(o + w) * D + j] = G[j][w];
        for (int c = 0; c <= D; c++) { V v = bb[D][c] * m; for (int w = 0; w < k; w++) dg[(long)(o + w) * (D + 1) + c] = v[w]; }
    }
    RESTORE;
}
