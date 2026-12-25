"""Smoke 1b: curation without leakage. Games are selected using a SELECTION sample of random-play
positions, and coverage is scored on a disjoint EVALUATION sample. Synthetic behaviour policy."""
import chess, random, json, os
from collections import Counter
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "smoke0_witness_closure_cpu.py")).read().split("N_GAMES =")[0]
ns = {}; exec(src, ns); patterns, behaviour_move = ns["patterns"], ns["behaviour_move"]
random.seed(7)
games = []
for _ in range(1200):
    b = chess.Board(); g = []
    while not b.is_game_over() and len(g) < 120:
        m = behaviour_move(b); g.append(patterns(b, m)); b.push(m)
    games.append(g)
def sample(npos):
    out = []
    for _ in range(npos):
        b = chess.Board()
        for _ in range(random.randint(10, 80)):
            if b.is_game_over(): break
            b.push(random.choice(list(b.legal_moves)))
        if not b.is_game_over(): out += [patterns(b, m) for m in b.legal_moves]
    return out
sel, ev = sample(250), sample(250)
res = {}
for lv in ["G1_square", "G2_displacement"]:
    ts = Counter(p[lv] for p in sel); te = Counter(p[lv] for p in ev); T = sum(te.values())
    gsets = [set(p[lv] for p in g) for g in games]; M = len(games); out = []
    for budget in [2, 5, 10, 20, 50]:
        seen, chosen = set(), set()
        for _ in range(budget):
            bi = max((i for i in range(M) if i not in chosen), key=lambda i: sum(ts[p] for p in gsets[i] - seen))
            chosen.add(bi); seen |= gsets[bi]
        greedy = sum(c for p, c in te.items() if p in seen) / T
        rnd = [sum(c for p, c in te.items() if p in set().union(*[gsets[i] for i in random.sample(range(M), budget)])) / T for _ in range(20)]
        # how many random games are needed to match greedy coverage?
        match = None
        for mm in [budget, 2*budget, 3*budget, 4*budget, 6*budget, 8*budget, 12*budget]:
            if mm > M: break
            r = sum(sum(c for p, c in te.items() if p in set().union(*[gsets[i] for i in random.sample(range(M), mm)])) / T for _ in range(10)) / 10
            if r >= greedy: match = mm; break
        out.append({"games": budget, "greedy": round(greedy, 4), "random_mean": round(sum(rnd)/len(rnd), 4),
                    "random_games_to_match": match})
    res[lv] = out; print(lv, out)
json.dump(res, open(os.path.join(here, "smoke1b_result.json"), "w"), indent=1)
