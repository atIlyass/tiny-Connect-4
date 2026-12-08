"""Generate solver-labeled positions on every core and build data/train.npz + data/test.npz.

Arrays: boards (N, 42), labels (N, 7) (0 L, 1 D, 2 W, 3 full), ply (N,). Test games use separate seeds.

usage: uv run prep.py --minutes 90
"""
import argparse
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from c4 import LABEL, ROOT, SOLVER, W, encode, legal, winning

DATA = ROOT / "data"


def run_games(minutes, procs, kmin, kmax, eps):
    """Run `procs` solver processes until the time budget is spent."""
    paths, jobs = [], []
    for i in range(procs):
        path = DATA / "raw" / f"games_{i}.txt"
        paths.append(path)
        jobs.append(subprocess.Popen([str(SOLVER), "games", str(i + 1), "1000000000", str(kmin), str(kmax), str(eps)],
                                     stdout=open(path, "w")))
    print(f"self-play: {procs} processes for {minutes:g} min", flush=True)
    end = time.time() + minutes * 60
    while time.time() < end:
        time.sleep(min(60, end - time.time()))
        print(f"  {count_lines(paths):,} positions labeled, {max(0, end - time.time()) / 60:.0f} min left", flush=True)
    for j in jobs:
        j.kill()
        j.wait()
    return paths


def opening_positions(k):
    """Every non-terminal position with ply <= k, one move order each."""
    seen, frontier, out = set(), [""], []
    for _ in range(k + 1):
        nxt = []
        for m in frontier:
            b = encode(m).tobytes()
            if b in seen:
                continue
            seen.add(b)
            out.append(m)
            nxt += [m + str(c + 1) for c in legal(m) if not winning(m + str(c + 1))]
        frontier = nxt
    return out


def label_opening(k, procs):
    moves = opening_positions(k)
    jobs, outs = [], []
    for i in range(procs):
        src, dst = DATA / "raw" / f"opening_in_{i}.txt", DATA / "raw" / f"opening_{i}.txt"
        src.write_text("\n".join(moves[i::procs]) + "\n")
        jobs.append(subprocess.Popen([str(SOLVER), "label"], stdin=open(src), stdout=open(dst, "w")))
        outs.append(dst)
    print(f"opening: labeling all {len(moves):,} positions up to ply {k} "
          f"(the first few hundred take minutes each, then it speeds up)", flush=True)
    while any(j.poll() is None for j in jobs):
        time.sleep(30)
        print(f"  {count_lines(outs):,}/{len(moves):,} opening positions labeled", flush=True)
    for j in jobs:
        if j.returncode:
            raise RuntimeError(f"solver exited with {j.returncode}")
    return outs


def count_lines(paths):
    return sum(p.read_bytes().count(b"\n") for p in paths if p.exists())


def parse(path):
    boards, labels, ply = [], [], []
    for line in open(path):
        moves, _, lab = line.strip().rpartition(" ")
        if len(lab) != W or not set(lab) <= set(LABEL) or not moves.isdigit() and moves:
            continue  # truncated last line
        boards.append(encode(moves))
        labels.append([LABEL[ch] for ch in lab])
        ply.append(len(moves))
    return (np.array(boards, np.uint8).reshape(-1, 42), np.array(labels, np.uint8).reshape(-1, W),
            np.array(ply, np.uint8))


def load(paths, pool):
    parts = pool.map(parse, paths)
    return [np.concatenate(x) for x in zip(*parts)]


def unique(boards, labels, ply):
    _, idx = np.unique(boards, axis=0, return_index=True)
    return boards[idx], labels[idx], ply[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=90, help="time budget for self-play games")
    ap.add_argument("--opening-ply", type=int, default=6, help="label every position up to this ply (-1: skip)")
    ap.add_argument("--kmin", type=int, default=6, help="games start with U(kmin, kmax) random plies")
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--eps", type=float, default=0.3, help="max per-game chance of a random move")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--test-procs", type=int, default=2, help="game processes whose output becomes the test set")
    a = ap.parse_args()
    (DATA / "raw").mkdir(parents=True, exist_ok=True)

    t = time.time()
    opening = label_opening(a.opening_ply, a.procs) if a.opening_ply >= 0 else []
    print(f"opening done in {time.time() - t:.0f}s", flush=True)
    games = run_games(a.minutes, a.procs, a.kmin, a.kmax, a.eps)
    test, train = games[:a.test_procs], games[a.test_procs:] + opening
    print("building train/test arrays...", flush=True)

    with Pool(a.procs) as pool:
        tr = unique(*load(train, pool))
        te = unique(*load(test, pool))
    tr_keys = tr[0].view(np.dtype((np.void, 42))).ravel()
    te_keys = te[0].view(np.dtype((np.void, 42))).ravel()
    keep = ~np.isin(tr_keys, te_keys)  # dedup against test
    tr = [x[keep] for x in tr]
    if not len(tr[0]) or not len(te[0]):
        raise SystemExit("no positions generated: check that solver/solver.exe runs")
    np.savez(DATA / "train.npz", boards=tr[0], labels=tr[1], ply=tr[2])
    np.savez(DATA / "test.npz", boards=te[0], labels=te[1], ply=te[2])
    print(f"train {len(tr[0]):,} positions, test {len(te[0]):,} (held out)")


if __name__ == "__main__":
    main()
