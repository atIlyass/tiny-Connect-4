"""Held-out accuracy by game stage, then games vs random, depth-N search engines and the perfect solver.

usage: uv run evaluate.py weights/c4.pt --games 200 --depths 2,4,6,8
"""
import argparse
import json
import random

import torch

from c4 import ROOT, Solver, encode, legal, winning
from train import Net, accuracy, load


def load_model(path, dev="cuda"):
    ck = torch.load(path, map_location=dev)
    m = Net(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    return m.eval()


@torch.no_grad()
def model_move(model, moves):
    logits, _ = model(torch.tensor(encode(moves), dtype=torch.long, device="cuda")[None])
    ok = legal(moves)
    return max(ok, key=lambda c: logits[0, c].item())


def opening_book():
    """Solver labels for every position up to ply 6, cached by prep.py."""
    book = {}
    for path in (ROOT / "data" / "raw").glob("opening_[0-9]*.txt"):
        for line in open(path):
            moves, _, lab = line.strip().rpartition(" ")
            book[encode(moves).tobytes()] = lab
    return book


def perfect_move(solver, scorer, moves, rng, book, cache):
    lab = book.get(encode(moves).tobytes()) or solver.labels(moves)
    for cls in "WD":
        cs = [c for c in range(7) if lab[c] == cls]
        if cs:
            return rng.choice(cs)
    # all moves lose: play the slowest loss
    if moves not in cache:
        cache[moves] = scorer.scores(moves)
    sc = cache[moves]
    best = max(s for s in sc if s is not None)
    return rng.choice([c for c in range(7) if sc[c] == best])


def random_move(moves, rng):
    return rng.choice(legal(moves))


def play(model, opponent, model_first, rng):
    """Returns (result for the model: 1 win / 0 draw / -1 loss, move string)."""
    moves = ""
    while len(moves) < 42:
        model_turn = (len(moves) % 2 == 0) == model_first
        c = model_move(model, moves) if model_turn else opponent(moves, rng)
        moves += str(c + 1)
        if winning(moves):
            return (1 if model_turn else -1), moves
    return 0, moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--depths", type=lambda s: [int(x) for x in s.split(",")], default=[2, 4, 6, 8],
                    help="search-engine opponents: how many moves ahead each one looks")
    a = ap.parse_args()
    rng = random.Random(0)
    model = load_model(a.weights)
    n_params = sum(p.numel() for p in model.parameters())

    teb, tel, ply = load(ROOT / "data" / "test.npz", "cuda")
    hits = accuracy(model, teb, tel)
    stages = {}
    for name, lo, hi in [("all", 0, 42), ("opening (ply 7-12)", 7, 12), ("early middle (13-20)", 13, 20),
                         ("late middle (21-30)", 21, 30), ("endgame (31-41)", 31, 41)]:
        m = (ply >= lo) & (ply <= hi)
        stages[name] = {"positions": int(m.sum()), "optimal": round(hits[m].float().mean().item(), 4)}
    print("move accuracy:", json.dumps(stages), flush=True)

    solver, scorer, book, cache = Solver(), Solver("score"), opening_book(), {}
    if not book:
        raise SystemExit("no opening book in data/raw: run prep.py (with --opening-ply 6) first")
    engines = {d: Solver("search", d, 1) for d in a.depths}
    opponents = ([("random", random_move)]
                 + [(f"search engine, depth {d}", lambda m, r, e=e: e.move(m)) for d, e in engines.items()]
                 + [("perfect solver", lambda m, r: perfect_move(solver, scorer, m, r, book, cache))])
    matches, longest_wins = {}, {}
    for opp_name, opp in opponents:
        for first in (True, False):
            key = f"vs {opp_name}, model moves {'first' if first else 'second'}"
            slow = opp_name == "perfect solver" and first
            print(f"{key}: playing {a.games} games"
                  + (" (the first game is slow: the solver works out its longest defenses)" if slow else ""), flush=True)
            res = []
            for g in range(a.games):
                r, mv = play(model, opp, first, rng)
                res.append(r)
                if r == 1 and len(mv) > len(longest_wins.get(key, "")):
                    longest_wins[key] = mv
                if (g + 1) % 20 == 0:
                    print(f"  {g + 1}/{a.games}: {res.count(1)} won, {res.count(0)} drawn, {res.count(-1)} lost", flush=True)
            matches[key] = {"win": res.count(1), "draw": res.count(0), "loss": res.count(-1)}
    for s in [solver, scorer, *engines.values()]:
        s.close()

    out = {"params": n_params, "move_accuracy": stages, "matches": matches, "longest_wins": longest_wins}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
