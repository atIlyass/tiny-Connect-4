"""Board encoding and the solver subprocess."""
import subprocess
from pathlib import Path

import numpy as np

W, H = 7, 6
ROOT = Path(__file__).parent
SOLVER = ROOT / "solver" / "solver.exe"
LABEL = {"L": 0, "D": 1, "W": 2, "x": 3}


def encode(moves: str) -> np.ndarray:
    """42 tokens, cell = row * 7 + col (row 0 = bottom): 0 empty, 1 side to move, 2 opponent."""
    board = np.zeros(W * H, np.uint8)
    heights = [0] * W
    me = len(moves) % 2
    for i, ch in enumerate(moves):
        c = ord(ch) - 49
        board[heights[c] * W + c] = 1 if i % 2 == me else 2
        heights[c] += 1
    return board


def winning(moves: str) -> bool:
    """True if the last move in `moves` made four in a row."""
    if not moves:
        return False
    grid, heights = {}, [0] * W
    for i, ch in enumerate(moves):
        c = ord(ch) - 49
        grid[(c, heights[c])] = i % 2
        heights[c] += 1
    c = ord(moves[-1]) - 49
    r, p = heights[c] - 1, (len(moves) - 1) % 2
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            x, y = c + s * dx, r + s * dy
            while grid.get((x, y)) == p:
                n += 1
                x, y = x + s * dx, y + s * dy
        if n >= 4:
            return True
    return False


def legal(moves: str) -> list[int]:
    return [c for c in range(W) if moves.count(str(c + 1)) < H]


class Solver:
    """Long-lived solver process.

    mode "label": labels(moves) -> 'WDLx...' (outcome of each column).
    mode "score": scores(moves) -> 7 exact scores, None for a full column (+ win, bigger = sooner; - loss).
    mode "search", depth, seed: move(moves) -> column a depth-limited engine plays."""

    def __init__(self, mode="label", *args):
        self.p = subprocess.Popen([str(SOLVER), mode, *map(str, args)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)

    def move(self, moves: str) -> int:
        return int(self._ask(moves)[-1]) - 1

    def _ask(self, moves: str) -> list[str]:
        self.p.stdin.write(moves + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline().split()
        if out[-1] == "invalid":
            raise ValueError(f"solver rejected position {moves!r}")
        return out

    def labels(self, moves: str) -> str:
        return self._ask(moves)[-1]

    def scores(self, moves: str) -> list:
        return [None if s == "x" else int(s) for s in self._ask(moves)[-7:]]

    def close(self):
        self.p.stdin.close()
        self.p.wait()
