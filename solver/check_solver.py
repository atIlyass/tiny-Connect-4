"""Check the C solver against a plain Python minimax on random late-game positions.

usage: python solver/check_solver.py [n_positions]
"""
import functools
import random
import subprocess
import sys
from pathlib import Path

SOLVER = Path(__file__).with_name("solver.exe")
W, H = 7, 6


def wins(cols, c, player):
    """True if `player` dropping in column c makes four."""
    r = len(cols[c])
    get = lambda x, y: cols[x][y] if 0 <= x < W and 0 <= y < len(cols[x]) else None
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            x, y = c + s * dx, r + s * dy
            while get(x, y) == player:
                n += 1
                x, y = x + s * dx, y + s * dy
        if n >= 4:
            return True
    return False


@functools.lru_cache(maxsize=None)
def value(state):
    """+1 win, 0 draw, -1 loss for the side to move. state = tuple of column strings."""
    cols = [list(s) for s in state]
    player = "ab"[sum(map(len, cols)) % 2]
    legal = [c for c in range(W) if len(cols[c]) < H]
    if not legal:
        return 0
    if any(wins(cols, c, player) for c in legal):
        return 1
    best = -1
    for c in legal:
        nxt = list(state)
        nxt[c] += player
        best = max(best, -value(tuple(nxt)))
        if best == 1:
            break
    return best


@functools.lru_cache(maxsize=None)
def score(state):
    """Exact score for the side to move, same convention as the C solver's `score` mode."""
    cols = [list(s) for s in state]
    n = sum(map(len, cols))
    player = "ab"[n % 2]
    legal = [c for c in range(W) if len(cols[c]) < H]
    if not legal:
        return 0
    if any(wins(cols, c, player) for c in legal):
        return (W * H + 1 - n) // 2
    return max(-score(tuple(s + player if i == c else s for i, s in enumerate(state))) for c in legal)


def ref_scores(moves):
    cols = [""] * W
    for i, ch in enumerate(moves):
        cols[int(ch) - 1] += "ab"[i % 2]
    player, n, out = "ab"[len(moves) % 2], len(moves), []
    for c in range(W):
        if len(cols[c]) == H:
            out.append("x")
        elif wins([list(s) for s in cols], c, player):
            out.append(str((W * H + 1 - n) // 2))
        else:
            out.append(str(-score(tuple(s + player if i == c else s for i, s in enumerate(cols)))))
    return out


def ref_labels(moves):
    cols = [""] * W
    for i, ch in enumerate(moves):
        cols[int(ch) - 1] += "ab"[i % 2]
    player = "ab"[len(moves) % 2]
    out = ""
    for c in range(W):
        if len(cols[c]) == H:
            out += "x"
        elif wins([list(s) for s in cols], c, player):
            out += "W"
        else:
            nxt = list(cols)
            nxt[c] += player
            out += "LDW"[-value(tuple(nxt)) + 1]
    return out


def random_prefix(rng, ply):
    while True:
        cols, moves = [[] for _ in range(W)], ""
        for i in range(ply):
            legal = [c for c in range(W) if len(cols[c]) < H]
            c = rng.choice(legal)
            if wins(cols, c, "ab"[i % 2]):
                break
            cols[c].append("ab"[i % 2])
            moves += str(c + 1)
        else:
            return moves


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = random.Random(0)
    prefixes = [random_prefix(rng, rng.randint(28, 38)) for _ in range(n)]
    out = subprocess.run([str(SOLVER), "label"], input="\n".join(prefixes) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    bad = 0
    for p, line in zip(prefixes, out):
        got = line.split()[-1]
        want = ref_labels(p)
        if got != want:
            bad += 1
            print("MISMATCH", p, "solver", got, "ref", want)
    print(f"{n - bad}/{n} positions agree (win/draw/loss labels)")

    late = [p for p in prefixes if len(p) >= 32]
    out = subprocess.run([str(SOLVER), "score"], input="\n".join(late) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    bad_s = 0
    for p, line in zip(late, out):
        got, want = line.split()[-7:], ref_scores(p)
        if got != want:
            bad_s += 1
            print("SCORE MISMATCH", p, "solver", got, "ref", want)
    print(f"{len(late) - bad_s}/{len(late)} positions agree (exact scores)")

    # depth 8 sees the end with <= 8 empty cells
    endgame = [p for p in prefixes if len(p) >= 34]
    out = subprocess.run([str(SOLVER), "search", "8", "1"], input="\n".join(endgame) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    bad_e = 0
    for p, line in zip(endgame, out):
        lab, c = ref_labels(p), int(line.split()[-1]) - 1
        best = max((ch for ch in lab if ch != "x"), key="LDW".index)
        if lab[c] != best:
            bad_e += 1
            print("ENGINE MISTAKE", p, "played", c + 1, "labels", lab)
    print(f"{len(endgame) - bad_e}/{len(endgame)} endgame moves perfect (depth-8 engine)")
    assert bad == 0 and bad_s == 0 and bad_e == 0


if __name__ == "__main__":
    main()
