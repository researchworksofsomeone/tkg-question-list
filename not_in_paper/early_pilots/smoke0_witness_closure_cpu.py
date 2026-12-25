"""Smoke test 0 (CPU, synthetic behaviour policy; NOT real data).
Purpose: (1) measure python-chess throughput for move/pattern extraction,
(2) check the witness-closure coverage formula  P(unseen) = (1-w(p))^n  against
actual subsample coverage when moves are correlated within games,
(3) show how coverage of random-play (OOD) legal moves grows with learner granularity.
Real Lichess logs replace the synthetic policy on molab (smoke test S2)."""
import chess, random, time, math, json, sys
from collections import Counter
random.seed(0)

def patterns(b, m):
    p = b.piece_at(m.from_square); pt = p.piece_type; col = p.color
    fx, fy = chess.square_file(m.from_square), chess.square_rank(m.from_square)
    tx, ty = chess.square_file(m.to_square), chess.square_rank(m.to_square)
    dx, dy = tx - fx, ty - fy
    if not col: dy = -dy                      # colour symmetry (mirror for black)
    cap = b.is_capture(m); ep = b.is_en_passant(m); cas = b.is_castling(m)
    promo = m.promotion or 0
    g = max(abs(dx), abs(dy)); ux, uy = (dx // g if g else 0), (dy // g if g else 0)
    return {
        "G0_exact": (b.board_fen(), b.turn, m.uci()),
        "G1_square": (col, pt, m.from_square, m.to_square, promo, cap),
        "G2_displacement": (pt, dx, dy, promo, cap, ep, cas),
        "G3_ray": (pt, ux, uy, promo != 0, cap, ep, cas),
    }

def behaviour_move(b):   # crude "human-like" bias: captures, checks, castling; rare underpromotion
    ms = list(b.legal_moves); w = []
    for m in ms:
        x = 1.0
        if b.is_capture(m): x *= 3
        if b.gives_check(m): x *= 2
        if b.is_castling(m): x *= 8
        if m.promotion and m.promotion != chess.QUEEN: x *= 0.01
        pt = b.piece_type_at(m.from_square)
        if pt == chess.KING and not b.is_castling(m): x *= 0.3
        w.append(x)
    return random.choices(ms, w)[0]

def play(policy, max_plies=120):
    b = chess.Board(); out = []
    while not b.is_game_over() and len(out) < max_plies:
        m = policy(b) if policy else random.choice(list(b.legal_moves))
        out.append(patterns(b, m)); b.push(m)
    return out

N_GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
t0 = time.time(); games = [play(behaviour_move) for _ in range(N_GAMES)]; t1 = time.time()
nmoves = sum(map(len, games))
print(f"behaviour games={N_GAMES} moves={nmoves} time={t1-t0:.1f}s -> {nmoves/(t1-t0):.0f} moves/s (incl. policy)")
# OOD test set: all legal moves from random-play positions
test = []
for _ in range(300):
    b = chess.Board(); k = random.randint(10, 80)
    for _ in range(k):
        if b.is_game_over(): break
        b.push(random.choice(list(b.legal_moves)))
    if b.is_game_over(): continue
    test += [patterns(b, m) for m in b.legal_moves]
print("OOD test legal moves:", len(test))
levels = ["G0_exact", "G1_square", "G2_displacement", "G3_ray"]
allmoves = [p for g in games for p in g]
res = {}
for L in levels:
    full = Counter(p[L] for p in allmoves); tot = sum(full.values())
    row = {}
    for n in [100, 1000, 10000, min(50000, nmoves)]:
        # actual: take first n moves of whole games (correlated, like real logs)
        seen = set(); c = 0
        for g in games:
            for p in g:
                if c >= n: break
                seen.add(p[L]); c += 1
            if c >= n: break
        actual = sum(p[L] in seen for p in test) / len(test)
        # predicted from witness mass estimated on the full log, i.i.d. formula
        pred = sum(1 - (1 - full.get(p[L], 0) / tot) ** n for p in test) / len(test)
        row[n] = (round(actual, 4), round(pred, 4))
    res[L] = row
    print(L, "distinct patterns in log:", len(full), " coverage of OOD moves (actual, iid-predicted):", row)
json.dump({k: {str(n): v for n, v in r.items()} for k, r in res.items()},
          open(__file__.replace(".py", "_result.json"), "w"), indent=1)
