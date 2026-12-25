"""Smoke test 1 (CPU, synthetic behaviour policy; NOT real data).
(a) coverage curves per granularity: actual (averaged over game orders) vs move-level and game-level formulas
(b) witness rank-frequency at G2
(c) curation: greedy coverage-maximising game selection vs random selection, same number of games
(d) planning: mate-in-1 solving with an ideal granularity-k world model (knows exactly the witnessed patterns,
    treats unwitnessed ones as illegal) vs one-step coverage.
Output: smoke1_result.json next to this file."""
import chess, random, json, math, sys, time, importlib.util, os
from collections import Counter, defaultdict
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s0", os.path.join(here, "smoke0_witness_closure_cpu.py"))
src = open(os.path.join(here, "smoke0_witness_closure_cpu.py")).read().split("N_GAMES =")[0]
ns = {}; exec(src, ns)                       # reuse patterns(), behaviour_move(), play()
patterns, behaviour_move = ns["patterns"], ns["behaviour_move"]
random.seed(1)
LV = ["G1_square", "G2_displacement", "G3_ray"]
t0 = time.time()
games = []
for _ in range(1200):
    b = chess.Board(); g = []
    while not b.is_game_over() and len(g) < 120:
        m = behaviour_move(b); g.append(patterns(b, m)); b.push(m)
    games.append(g)
print("games", len(games), "moves", sum(map(len, games)), f"{time.time()-t0:.0f}s")
# OOD test: legal moves from random-play positions
test = []
for _ in range(250):
    b = chess.Board()
    for _ in range(random.randint(10, 80)):
        if b.is_game_over(): break
        b.push(random.choice(list(b.legal_moves)))
    if not b.is_game_over(): test += [patterns(b, m) for m in b.legal_moves]
res = {"n_test": len(test)}
# (a) coverage curves
M = len(games); L = sum(map(len, games)) / M
curves = {}
for lv in LV:
    allp = [p[lv] for g in games for p in g]; cnt = Counter(allp); tot = len(allp)
    q = Counter(); [q.update(set(p[lv] for p in g)) for g in games]
    tp = Counter(p[lv] for p in test); T = len(test)
    rows = []
    for m in [1, 2, 5, 10, 20, 50, 100, 200, 400]:
        acts = []
        for rep in range(8):
            idx = random.sample(range(M), m); seen = set(p[lv] for i in idx for p in games[i])
            acts.append(sum(c for p, c in tp.items() if p in seen) / T)
        n = m * L
        mv = sum(c * (1 - (1 - cnt.get(p, 0) / tot) ** n) for p, c in tp.items()) / T
        gm = sum(c * (1 - (1 - q.get(p, 0) / M) ** m) for p, c in tp.items()) / T
        rows.append({"games": m, "moves": round(n), "actual": round(sum(acts)/len(acts), 4),
                     "move_formula": round(mv, 4), "game_formula": round(gm, 4)})
    curves[lv] = rows
    print(lv, [(r["games"], r["actual"], r["game_formula"], r["move_formula"]) for r in rows])
res["curves"] = curves
# (b) rank-frequency at G2
c2 = Counter(p["G2_displacement"] for g in games for p in g); tot2 = sum(c2.values())
res["g2_rank_freq"] = [round(v / tot2, 8) for _, v in c2.most_common()]
# (c) curation: greedy max coverage of the test-pattern mass (uses only log statistics + nu)
cur = {}
for lv in ["G1_square", "G2_displacement"]:
    tp = Counter(p[lv] for p in test); T = len(test)
    gsets = [set(p[lv] for p in g) for g in games]
    out = []
    for budget in [2, 5, 10, 20, 50]:
        seen = set(); chosen = set()
        for _ in range(budget):
            best, bi = -1, None
            for i, s in enumerate(gsets):
                if i in chosen: continue
                gain = sum(tp[p] for p in s - seen)
                if gain > best: best, bi = gain, i
            chosen.add(bi); seen |= gsets[bi]
        greedy = sum(c for p, c in tp.items() if p in seen) / T
        rnd = []
        for rep in range(10):
            s = set().union(*[gsets[i] for i in random.sample(range(M), budget)])
            rnd.append(sum(c for p, c in tp.items() if p in s) / T)
        out.append({"games": budget, "greedy": round(greedy, 4), "random_mean": round(sum(rnd)/len(rnd), 4)})
    cur[lv] = out; print("curation", lv, out)
res["curation"] = cur
# (d) mate-in-1 positions from random play
puzzles = []
tries = 0
while len(puzzles) < 150 and tries < 20000:
    tries += 1; b = chess.Board()
    for _ in range(random.randint(10, 70)):
        if b.is_game_over(): break
        b.push(random.choice(list(b.legal_moves)))
    if b.is_game_over(): continue
    mates = [m for m in b.legal_moves if (b.push(m) or b.is_checkmate(), b.pop())[0]]
    if mates: puzzles.append(b.copy())
print("mate-in-1 puzzles", len(puzzles))
plan = {}
for lv in LV:
    rows = []
    for m in [5, 20, 100, 400]:
        reps = []
        for rep in range(3):
            idx = random.sample(range(M), m); seen = set(p[lv] for i in idx for p in games[i])
            solved = 0
            for b in puzzles:
                pick = None
                for mv in b.legal_moves:
                    if patterns(b, mv)[lv] not in seen: continue       # model does not know this move
                    b.push(mv)
                    if b.is_check():
                        replies = [r for r in b.legal_moves if patterns(b, r)[lv] in seen]
                        if not replies: pick = mv               # model believes this mates
                    b.pop()
                    if pick: break
                if pick is not None:
                    b.push(pick); solved += b.is_checkmate(); b.pop()
            reps.append(solved / len(puzzles))
        rows.append({"games": m, "solve_rate": round(sum(reps)/len(reps), 4)})
    plan[lv] = rows; print("mate1", lv, rows)
res["mate_in_1"] = plan
json.dump(res, open(os.path.join(here, "smoke1_result.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
