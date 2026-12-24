/*
 * rass-sim: place GPU-sharing tasks on a cluster, one at a time, and report what happens.
 *
 * Input (stdin, whitespace separated):
 *   N K T
 *   N nodes:  cpu_milli memory_mib gpus model
 *   K types:  cpu_milli memory_mib num_gpu gpu_milli model_mask weight
 *   T tasks:  type
 * Output (stdout): one line per task, "node gpu_mask" (node -1 when it did not fit),
 *   then "end allocated_milli".
 *
 * Usage: rass-sim POLICY [SEED]   with POLICY one of random bestfit dotprod packing clustering fgd
 *
 * Fragmentation follows Weng et al., "Beware of Fragmentation", USENIX ATC 2023: for a task
 * type that cannot run on a node, all of the node's free GPU is a fragment; for one that can,
 * the fragment is the free GPU it could not use. A node's fragmentation is the expectation
 * over the type weights. FGD places each task where that expectation grows the least.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXG 8
#define FULL 1000

typedef struct { int cpu, mem, ngpu, model; int cpu_free, mem_free; int free[MAXG]; } Node;
typedef struct { int cpu, mem, ngpu, milli; uint32_t mask; double w; } Type;

static Node *nodes;
static Type *types;
static int N, K, T;

static int fits(const Node *n, const Type *t) {
    if (n->cpu_free < t->cpu || n->mem_free < t->mem) return 0;
    if (t->ngpu == 0) return 1;
    if (t->mask && !(t->mask & (1u << n->model))) return 0;
    if (t->milli < FULL) {
        for (int g = 0; g < n->ngpu; g++) if (n->free[g] >= t->milli) return 1;
        return 0;
    }
    int whole = 0;
    for (int g = 0; g < n->ngpu; g++) whole += n->free[g] == FULL;
    return whole >= t->ngpu;
}

/* The free GPU on this node that a task of type t could not use. */
static double frag_one(const Node *n, const Type *t) {
    int all = 0, part = 0;
    for (int g = 0; g < n->ngpu; g++) all += n->free[g];
    if (!fits(n, t)) return all;
    if (t->ngpu == 0) return 0;
    if (t->milli < FULL) {
        for (int g = 0; g < n->ngpu; g++) if (n->free[g] < t->milli) part += n->free[g];
        return part;
    }
    for (int g = 0; g < n->ngpu; g++) if (n->free[g] < FULL) part += n->free[g];
    return part;
}

static double frag(const Node *n) {
    double f = 0;
    if (n->ngpu == 0) return 0;
    for (int k = 0; k < K; k++) f += types[k].w * frag_one(n, &types[k]);
    return f;
}

/* Apply type t to node n on the GPUs in mask, or take it back (sign -1). */
static void apply(Node *n, const Type *t, uint32_t mask, int sign) {
    n->cpu_free -= sign * t->cpu;
    n->mem_free -= sign * t->mem;
    for (int g = 0; g < n->ngpu; g++)
        if (mask & (1u << g)) n->free[g] -= sign * (t->milli < FULL ? t->milli : FULL);
}

/* Candidate GPU sets on a node: for a shared task, one GPU per distinct free amount that fits;
 * for whole GPUs, the first free ones (any choice of fully free GPUs is the same). */
static int candidates(const Node *n, const Type *t, uint32_t *out) {
    int c = 0;
    if (t->ngpu == 0) { out[c++] = 0; return c; }
    if (t->milli < FULL) {
        for (int g = 0; g < n->ngpu; g++) {
            if (n->free[g] < t->milli) continue;
            int seen = 0;
            for (int h = 0; h < g; h++) if (n->free[h] == n->free[g]) seen = 1;
            if (!seen) out[c++] = 1u << g;
        }
        return c;
    }
    uint32_t m = 0; int need = t->ngpu;
    for (int g = 0; g < n->ngpu && need; g++) if (n->free[g] == FULL) { m |= 1u << g; need--; }
    out[c++] = m;
    return c;
}

static int gpu_free(const Node *n) { int s = 0; for (int g = 0; g < n->ngpu; g++) s += n->free[g]; return s; }

/* Smaller is better: what is left on the node after placing, as shares of its size. */
static double leftover(const Node *n, const Type *t) {
    double s = (double)(n->cpu_free - t->cpu) / n->cpu + (double)(n->mem_free - t->mem) / n->mem;
    if (n->ngpu) s += (double)(gpu_free(n) - t->ngpu * (t->milli < FULL ? t->milli : FULL)) / (FULL * n->ngpu);
    return s;
}

static uint32_t best_fit_gpu(const Node *n, const Type *t, uint32_t *cand, int c) {
    if (t->ngpu == 0 || t->milli >= FULL) return cand[0];
    int best = -1, bestfree = 1 << 30;
    for (int i = 0; i < c; i++) {
        int g = __builtin_ctz(cand[i]);
        if (n->free[g] < bestfree) { bestfree = n->free[g]; best = i; }
    }
    return cand[best];
}

static uint64_t rng = 88172645463325252ull;
static uint64_t next_random(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

/* Fragmentation cache: delta[k][n] holds FGD's best growth for type k on node n, valid while the
 * node's version is unchanged. Most arrivals change one node, so most entries survive. */
static double *delta_cache; static uint32_t *mask_cache; static int *stamp; static int *version;
static int *hosted; /* hosted[k * N + i]: tasks of shape k on node i, for clustering */

static double fgd_on(int i, int k, uint32_t *chosen) {
    size_t at = (size_t)k * N + i;
    if (stamp[at] == version[i]) { *chosen = mask_cache[at]; return delta_cache[at]; }
    Node *n = &nodes[i]; Type *t = &types[k];
    uint32_t cand[MAXG + 1]; int c = candidates(n, t, cand);
    double before = frag(n), best = 1e300; uint32_t pick = cand[0];
    for (int j = 0; j < c; j++) {
        apply(n, t, cand[j], 1);
        double d = frag(n) - before;
        apply(n, t, cand[j], -1);
        if (d < best - 1e-9) { best = d; pick = cand[j]; }
    }
    delta_cache[at] = best; mask_cache[at] = pick; stamp[at] = version[i];
    *chosen = pick;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: rass-sim POLICY [SEED] < input\n"); return 2; }
    const char *policy = argv[1];
    if (argc > 2) { rng ^= strtoull(argv[2], NULL, 10) * 0x9E3779B97F4A7C15ull; for (int i = 0; i < 20; i++) next_random(); }
    int p = !strcmp(policy, "random") ? 0 : !strcmp(policy, "bestfit") ? 1 : !strcmp(policy, "dotprod") ? 2
          : !strcmp(policy, "packing") ? 3 : !strcmp(policy, "fgd") ? 4 : !strcmp(policy, "clustering") ? 5 : -1;
    if (p < 0) { fprintf(stderr, "unknown policy %s\n", policy); return 2; }
    if (scanf("%d %d %d", &N, &K, &T) != 3 || N <= 0 || K <= 0 || T < 0 || N > 100000 || K > 10000) {
        fprintf(stderr, "bad header\n"); return 2;
    }
    nodes = calloc(N, sizeof *nodes); types = calloc(K, sizeof *types);
    for (int i = 0; i < N; i++) {
        Node *n = &nodes[i];
        if (scanf("%d %d %d %d", &n->cpu, &n->mem, &n->ngpu, &n->model) != 4 || n->ngpu < 0 || n->ngpu > MAXG
            || n->cpu <= 0 || n->mem <= 0 || n->model < 0 || n->model > 31) { fprintf(stderr, "bad node %d\n", i); return 2; }
        n->cpu_free = n->cpu; n->mem_free = n->mem;
        for (int g = 0; g < n->ngpu; g++) n->free[g] = FULL;
    }
    double wsum = 0;
    for (int k = 0; k < K; k++) {
        Type *t = &types[k]; unsigned mask;
        if (scanf("%d %d %d %d %u %lf", &t->cpu, &t->mem, &t->ngpu, &t->milli, &mask, &t->w) != 6 || t->ngpu < 0
            || t->ngpu > MAXG || t->milli < 0 || t->milli > FULL || (t->ngpu > 1 && t->milli != FULL) || t->w < 0) {
            fprintf(stderr, "bad type %d\n", k); return 2;
        }
        t->mask = mask; wsum += t->w;
    }
    if (wsum <= 0) { fprintf(stderr, "type weights sum to zero\n"); return 2; }
    for (int k = 0; k < K; k++) types[k].w /= wsum;
    if (p == 4) {
        delta_cache = malloc(sizeof(double) * K * N); mask_cache = malloc(sizeof(uint32_t) * K * N);
        stamp = malloc(sizeof(int) * K * N); version = calloc(N, sizeof(int));
        for (size_t i = 0; i < (size_t)K * N; i++) stamp[i] = -1;
    }
    if (p == 5) hosted = calloc((size_t)K * N, sizeof(int));
    long allocated = 0;
    int *feasible = malloc(sizeof(int) * N);
    for (int a = 0; a < T; a++) {
        int k;
        if (scanf("%d", &k) != 1 || k < 0 || k >= K) { fprintf(stderr, "bad task %d\n", a); return 2; }
        Type *t = &types[k];
        int nf = 0;
        for (int i = 0; i < N; i++) if (fits(&nodes[i], t)) feasible[nf++] = i;
        if (!nf) { printf("-1 0\n"); continue; }
        int best = -1; uint32_t mask = 0; double bs = 1e300, tie = 1e300;
        for (int j = 0; j < nf; j++) {
            int i = feasible[j]; Node *n = &nodes[i];
            uint32_t cand[MAXG + 1], m; int c; double s, s2 = 0;
            switch (p) {
            case 0: s = 0; m = 0; break;
            case 1: c = candidates(n, t, cand); m = best_fit_gpu(n, t, cand, c); s = leftover(n, t); break;
            case 2: {
                c = candidates(n, t, cand); m = best_fit_gpu(n, t, cand, c);
                double g = n->ngpu ? (double)t->ngpu * (t->milli < FULL ? t->milli : FULL) / (FULL * n->ngpu) * gpu_free(n) / (FULL * n->ngpu) : 0;
                s = -((double)t->cpu / n->cpu * n->cpu_free / n->cpu + (double)t->mem / n->mem * n->mem_free / n->mem + g);
                break; }
            case 3: {
                c = candidates(n, t, cand); m = best_fit_gpu(n, t, cand, c);
                int used = n->cpu_free < n->cpu, shared = 0;
                if (t->ngpu && t->milli < FULL) { int g = __builtin_ctz(m); shared = n->free[g] < FULL; }
                s = -(2 * shared + used); s2 = leftover(n, t); break; }
            case 4: s = fgd_on(i, k, &m); s2 = leftover(n, t); break;
            default: /* clustering: with tasks of the same shape, then best fit */
                c = candidates(n, t, cand); m = best_fit_gpu(n, t, cand, c);
                s = -hosted[(size_t)k * N + i]; s2 = leftover(n, t); break;
            }
            if (s < bs - 1e-9 || (s < bs + 1e-9 && s2 < tie - 1e-9)) { bs = s; tie = s2; best = i; mask = m; }
        }
        if (p == 0) {
            best = feasible[next_random() % nf];
            uint32_t cand[MAXG + 1]; int c = candidates(&nodes[best], t, cand);
            mask = cand[next_random() % c];
        }
        apply(&nodes[best], t, mask, 1);
        if (p == 4) version[best]++;
        if (p == 5) hosted[(size_t)k * N + best]++;
        allocated += (long)t->ngpu * (t->milli < FULL ? t->milli : FULL);
        printf("%d %u\n", best, mask);
    }
    printf("end %ld\n", allocated);
    free(feasible); free(nodes); free(types);
    free(delta_cache); free(mask_cache); free(stamp); free(version); free(hosted);
    return 0;
}
