// Perfect Connect-4 solver (bitboard negamax, after Pascal Pons' design) + data generator.
//
//   solver label              read move strings ("4453...", columns 1-7) on stdin,
//                             print "<moves> <7 labels>" per line, flushed (W/D/L per column, x = full)
//   solver score              same input, prints "<moves> s1 .. s7": exact score per column, slower
//                             (+n = win, bigger is sooner; -n = loss, closer to 0 is later; x = full)
//   solver search DEPTH SEED  same input, prints "<moves> <col>": a classic depth-limited engine's move
//                             (alpha-beta DEPTH plies ahead, then counts threats; random among ties)
//   solver games SEED N KMIN KMAX EPS
//                             play N games; plies <= K ~ U(KMIN, KMAX) are random, later moves
//                             are perfect except a random move with prob eps ~ U(0, EPS);
//                             print every labeled position with ply > K
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define H 6
#define SZ (W * H)
typedef uint64_t u64;

static u64 BOTTOM, BOARD;
static inline u64 top_col(int c) { return (1ULL << (H - 1)) << (c * (H + 1)); }
static inline u64 bot_col(int c) { return 1ULL << (c * (H + 1)); }
static inline u64 col_mask(int c) { return ((1ULL << H) - 1) << (c * (H + 1)); }

typedef struct { u64 cur, mask; int moves; } Pos;  // cur = stones of the side to move

static inline int can_play(const Pos *p, int c) { return (p->mask & top_col(c)) == 0; }
static inline void play_bit(Pos *p, u64 mv) { p->cur ^= p->mask; p->mask |= mv; p->moves++; }
static inline void play_col(Pos *p, int c) { play_bit(p, (p->mask + bot_col(c)) & col_mask(c)); }

// empty cells that would complete four for `pos`
static u64 win_cells(u64 pos, u64 mask) {
    u64 r = (pos << 1) & (pos << 2) & (pos << 3);
    const int d[3] = {H + 1, H, H + 2};
    for (int i = 0; i < 3; i++) {
        int s = d[i];
        u64 p = (pos << s) & (pos << 2 * s);
        r |= p & (pos << 3 * s);
        r |= p & (pos >> s);
        p = (pos >> s) & (pos >> 2 * s);
        r |= p & (pos << s);
        r |= p & (pos >> 3 * s);
    }
    return r & (BOARD ^ mask);
}
static inline u64 possible(const Pos *p) { return (p->mask + BOTTOM) & BOARD; }
static inline int can_win_next(const Pos *p) { return (win_cells(p->cur, p->mask) & possible(p)) != 0; }
static inline int wins_col(const Pos *p, int c) { return (win_cells(p->cur, p->mask) & possible(p) & col_mask(c)) != 0; }
static u64 non_losing(const Pos *p) {
    u64 pm = possible(p), opp = win_cells(p->cur ^ p->mask, p->mask), forced = pm & opp;
    if (forced) {
        if (forced & (forced - 1)) return 0;
        pm = forced;
    }
    return pm & ~(opp >> 1);
}

// Transposition table: index = key % TT_SIZE, check = low 32 bits. TT_SIZE is odd and
// TT_SIZE * 2^32 > max key (< 2^50), so (index, check) identifies a key exactly (CRT).
#define TT_SIZE ((1u << 23) + 1)
#define TT_OFF 64
static uint32_t *tt_k;
static uint8_t *tt_v;
static inline u64 key(const Pos *p) { return p->cur + p->mask; }
static inline void tt_put(u64 k, int v) { size_t i = k % TT_SIZE; tt_k[i] = (uint32_t)k; tt_v[i] = (uint8_t)(v + TT_OFF); }
static inline int tt_get(u64 k, int *v) {
    size_t i = k % TT_SIZE;
    if (tt_v[i] && tt_k[i] == (uint32_t)k) { *v = tt_v[i] - TT_OFF; return 1; }
    return 0;
}

static const int ORDER[W] = {3, 2, 4, 1, 5, 0, 6};

// precondition: side to move cannot win immediately. Stored TT value is an upper bound.
static int negamax(const Pos *P, int alpha, int beta) {
    u64 next = non_losing(P);
    if (!next) return -(SZ - P->moves) / 2;
    if (P->moves >= SZ - 2) return 0;
    int lo = -(SZ - 2 - P->moves) / 2;
    if (alpha < lo) { alpha = lo; if (alpha >= beta) return alpha; }
    int hi = (SZ - 1 - P->moves) / 2, v;
    if (tt_get(key(P), &v)) hi = v;
    if (beta > hi) { beta = hi; if (alpha >= beta) return beta; }

    u64 mv[W]; int sc[W], n = 0;
    for (int i = W - 1; i >= 0; i--) {
        u64 m = next & col_mask(ORDER[i]);
        if (!m) continue;
        int s = __builtin_popcountll(win_cells(P->cur | m, P->mask)), j = n++;
        while (j > 0 && sc[j - 1] > s) { mv[j] = mv[j - 1]; sc[j] = sc[j - 1]; j--; }
        mv[j] = m; sc[j] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        Pos P2 = *P;
        play_bit(&P2, mv[i]);
        int s = -negamax(&P2, -beta, -alpha);
        if (s >= beta) return s;
        if (s > alpha) alpha = s;
    }
    tt_put(key(P), alpha);
    return alpha;
}

// weak: >0 win, 0 draw, <0 loss for the side to move.
// strong: exact score, positive = win (bigger = sooner), negative = loss (closer to 0 = later)
static int solve(const Pos *P, int weak) {
    if (can_win_next(P)) return weak ? 1 : (SZ + 1 - P->moves) / 2;
    int lo = weak ? -1 : -(SZ - P->moves) / 2, hi = weak ? 1 : (SZ + 1 - P->moves) / 2;
    while (lo < hi) {
        int med = lo + (hi - lo) / 2;
        if (med <= 0 && lo / 2 < med) med = lo / 2;
        else if (med >= 0 && hi / 2 > med) med = hi / 2;
        int r = negamax(P, med, med + 1);
        if (r <= med) hi = r; else lo = r;
    }
    return lo;
}

// outcome for the side to move after playing each column
static void label(const Pos *P, char out[W + 1]) {
    for (int c = 0; c < W; c++) {
        if (!can_play(P, c)) { out[c] = 'x'; continue; }
        if (wins_col(P, c)) { out[c] = 'W'; continue; }
        Pos P2 = *P;
        play_col(&P2, c);
        int s = solve(&P2, 1);
        out[c] = s > 0 ? 'L' : s < 0 ? 'W' : 'D';
    }
    out[W] = 0;
}

static u64 rng;
static u64 rnd(void) {  // splitmix64
    u64 z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rndu(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

static int rand_legal(const Pos *P) {
    int cs[W], n = 0;
    for (int c = 0; c < W; c++) if (can_play(P, c)) cs[n++] = c;
    return cs[rnd() % n];
}
static int best_of(const char *lab) {  // random column among the best outcome class
    const char *cls = "WDL";
    for (int k = 0; k < 3; k++) {
        int cs[W], n = 0;
        for (int c = 0; c < W; c++) if (lab[c] == cls[k]) cs[n++] = c;
        if (n) return cs[rnd() % n];
    }
    return -1;
}

static void run_games(u64 seed, long n, int kmin, int kmax, double epsmax) {
    rng = seed * 0x2545F4914F6CDD1DULL + 1;
    char mv[SZ + 1], lab[W + 1];
    for (long g = 0; g < n; g++) {
        Pos P = {0, 0, 0};
        double eps = rndu() * epsmax;
        int K = kmin + (int)(rnd() % (u64)(kmax - kmin + 1));
        while (P.moves < SZ) {
            int c;
            if (P.moves <= K) c = rand_legal(&P);
            else {
                mv[P.moves] = 0;
                label(&P, lab);
                printf("%s %s\n", mv, lab);
                fflush(stdout);
                c = rndu() < eps ? rand_legal(&P) : best_of(lab);
            }
            if (wins_col(&P, c)) break;
            mv[P.moves] = (char)('1' + c);
            play_col(&P, c);
        }
    }
    fflush(stdout);
}

// depth-limited engine
#define BIG 1000
static int heuristic(const Pos *P) {  // cells that would complete four: mine minus opponent's
    return __builtin_popcountll(win_cells(P->cur, P->mask)) - __builtin_popcountll(win_cells(P->cur ^ P->mask, P->mask));
}
static int search(const Pos *P, int depth, int alpha, int beta) {
    if (can_win_next(P)) return BIG - P->moves;
    if (P->moves == SZ) return 0;
    if (depth == 0) return heuristic(P);
    for (int i = 0; i < W; i++) {
        if (!can_play(P, ORDER[i])) continue;
        Pos P2 = *P;
        play_col(&P2, ORDER[i]);
        int s = -search(&P2, depth - 1, -beta, -alpha);
        if (s >= beta) return s;
        if (s > alpha) alpha = s;
    }
    return alpha;
}
static int engine_move(const Pos *P, int depth) {
    int sc[W], best = -2 * BIG;
    for (int c = 0; c < W; c++) {
        sc[c] = -2 * BIG;
        if (!can_play(P, c)) continue;
        if (wins_col(P, c)) return c;
        Pos P2 = *P;
        play_col(&P2, c);
        sc[c] = -search(&P2, depth - 1, -2 * BIG, 2 * BIG);
        if (sc[c] > best) best = sc[c];
    }
    int cs[W], n = 0;
    for (int c = 0; c < W; c++) if (can_play(P, c) && sc[c] == best) cs[n++] = c;
    return cs[rnd() % n];
}

// mode 0: labels, 1: exact scores, 2: engine move at `depth`
static void run_label(int mode, int depth) {
    char line[256], lab[W + 1];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n ")] = 0;
        Pos P = {0, 0, 0};
        int ok = 1;
        for (char *s = line; *s; s++) {
            int c = *s - '1';
            if (c < 0 || c >= W || !can_play(&P, c) || wins_col(&P, c)) { ok = 0; break; }
            play_col(&P, c);
        }
        if (!ok || P.moves == SZ) { printf("%s invalid\n", line); fflush(stdout); continue; }
        if (mode == 2) {
            printf("%s %d\n", line, engine_move(&P, depth) + 1);
            fflush(stdout);
            continue;
        }
        int strong = mode == 1;
        if (strong) {
            printf("%s", line);
            for (int c = 0; c < W; c++) {
                Pos P2 = P;
                if (!can_play(&P, c)) { printf(" x"); continue; }
                if (wins_col(&P, c)) { printf(" %d", (SZ + 1 - P.moves) / 2); continue; }
                play_col(&P2, c);
                printf(" %d", -solve(&P2, 0));
            }
            printf("\n");
        } else {
            label(&P, lab);
            printf("%s %s\n", line, lab);
        }
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    for (int c = 0; c < W; c++) BOTTOM |= bot_col(c);
    BOARD = BOTTOM * ((1ULL << H) - 1);
    tt_k = calloc(TT_SIZE, sizeof *tt_k);
    tt_v = calloc(TT_SIZE, 1);
    if (!tt_k || !tt_v) { fprintf(stderr, "out of memory\n"); return 1; }
    if (argc >= 2 && !strcmp(argv[1], "label")) run_label(0, 0);
    else if (argc >= 2 && !strcmp(argv[1], "score")) run_label(1, 0);
    else if (argc == 4 && !strcmp(argv[1], "search")) {
        rng = strtoull(argv[3], 0, 10) * 0x2545F4914F6CDD1DULL + 1;
        run_label(2, atoi(argv[2]));
    } else if (argc == 7 && !strcmp(argv[1], "games"))
        run_games(strtoull(argv[2], 0, 10), atol(argv[3]), atoi(argv[4]), atoi(argv[5]), atof(argv[6]));
    else {
        fprintf(stderr, "usage: solver label | solver score | solver search DEPTH SEED | solver games SEED N KMIN KMAX EPS\n");
        return 2;
    }
    return 0;
}
