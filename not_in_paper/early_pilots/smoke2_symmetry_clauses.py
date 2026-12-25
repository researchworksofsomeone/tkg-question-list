"""Smoke test 2 (CPU, synthetic behaviour policy; NOT real data).
Question: when a learner uses the translation symmetry (G2: piece, dx, dy, flags) to judge legality,
where do its mistakes go?  Prediction (Result 7): after the local clauses (target not own piece, path clear,
king safe) are added, the remaining false 'legal' calls fall almost entirely in the symmetry-breaking set
B_G = rules whose truth depends on absolute position or game state (pawn double step only from the 2nd rank,
promotion only on the last rank, castling rights, en passant timing).
Learners compared on every candidate (from, to, promotion) of random-play positions:
  L_G2        : legal iff the G2 pattern was witnessed in the log
  L_G2+clauses: L_G2 AND target not own piece AND path clear AND own king safe after the move
Output: smoke2_result.json next to this file."""
import chess, random, json, os, time
from collections import Counter
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "smoke0_witness_closure_cpu.py")).read().split("N_GAMES =")[0]
ns = {}; exec(src, ns); patterns, behaviour_move = ns["patterns"], ns["behaviour_move"]
random.seed(2); t0 = time.time()
W = Counter()
for _ in range(400):
    b = chess.Board(); k = 0
    while not b.is_game_over() and k < 120:
        m = behaviour_move(b); W[patterns(b, m)["G2_displacement"]] += 1; b.push(m); k += 1
SLIDERS = {chess.BISHOP, chess.ROOK, chess.QUEEN}
def path_clear(b, m):
    pt = b.piece_type_at(m.from_square)
    if pt in SLIDERS or (pt == chess.PAWN and abs(m.to_square - m.from_square) == 16):
        return not any(b.piece_at(s) for s in chess.SquareSet.between(m.from_square, m.to_square))
    if pt == chess.KING and abs(m.to_square - m.from_square) == 2:  # castling path
        return not any(b.piece_at(s) for s in chess.SquareSet.between(m.from_square, m.to_square))
    return True
def king_safe(b, m):
    try:
        bb = b.copy(stack=False); bb.push(m); return not bb.was_into_check()
    except Exception:
        return False
def why_illegal(b, m):
    t = b.piece_at(m.to_square)
    if t and t.color == b.turn: return "target holds own piece"
    if not path_clear(b, m): return "path blocked"
    if b.is_pseudo_legal(m): return "own king left in check"
    return "symmetry-breaking rule (B_G)"
stats = {"L_G2": Counter(), "L_G2+clauses": Counter()}
bg_detail = Counter(); n_pos = 0; n_cand = 0; n_legal = 0
for _ in range(150):
    b = chess.Board()
    for _ in range(random.randint(10, 80)):
        if b.is_game_over(): break
        b.push(random.choice(list(b.legal_moves)))
    if b.is_game_over(): continue
    n_pos += 1; legal = set(b.legal_moves)
    for fs in chess.SquareSet(b.occupied_co[b.turn]):
        pt = b.piece_type_at(fs)
        for ts in chess.SQUARES:
            if ts == fs: continue
            promos = [None]
            if pt == chess.PAWN and chess.square_rank(ts) in (0, 7): promos = [None, chess.QUEEN]
            for pr in promos:
                m = chess.Move(fs, ts, pr); n_cand += 1; truth = m in legal; n_legal += truth
                p = patterns(b, m)["G2_displacement"]; seen = W[p] > 0
                pred = {"L_G2": seen,
                        "L_G2+clauses": seen and why_illegal(b, m) == "symmetry-breaking rule (B_G)" if not truth else seen}
                # for legal moves the clauses are satisfied by definition, so prediction = seen
                if not truth and seen:
                    pred["L_G2+clauses"] = why_illegal(b, m) == "symmetry-breaking rule (B_G)"
                for name, pv in pred.items():
                    if truth and pv: stats[name]["true legal"] += 1
                    elif truth and not pv: stats[name]["missed legal (unwitnessed)"] += 1
                    elif (not truth) and pv:
                        r = why_illegal(b, m); stats[name]["false legal: " + r] += 1
                        if name == "L_G2+clauses":
                            d = ("pawn double step off its start rank" if pt == chess.PAWN and abs(ts - fs) == 16 else
                                 "pawn reaches last rank without promoting" if pt == chess.PAWN and pr is None and chess.square_rank(ts) in (0, 7) else
                                 "castling without the right / through attack" if pt == chess.KING and abs(ts - fs) == 2 else
                                 "pawn diagonal to empty square (en passant timing)" if pt == chess.PAWN and abs(ts - fs) in (7, 9) else
                                 "other")
                            bg_detail[d] += 1
                    else: stats[name]["true illegal"] += 1
res = {"positions": n_pos, "candidates": n_cand, "legal": n_legal, "log_moves": sum(W.values()),
       "witnessed_G2_patterns": len(W), "stats": {k: dict(v) for k, v in stats.items()},
       "B_G_breakdown_after_clauses": dict(bg_detail), "seconds": round(time.time() - t0, 1)}
for name, c in stats.items():
    fl = sum(v for k, v in c.items() if k.startswith("false legal"))
    res[name + "_false_legal"] = fl
    res[name + "_share_of_false_legal_in_B_G"] = round(c.get("false legal: symmetry-breaking rule (B_G)", 0) / max(fl, 1), 4)
    res[name + "_precision"] = round(c["true legal"] / max(c["true legal"] + fl, 1), 4)
    res[name + "_recall"] = round(c["true legal"] / max(n_legal, 1), 4)
json.dump(res, open(os.path.join(here, "smoke2_result.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
