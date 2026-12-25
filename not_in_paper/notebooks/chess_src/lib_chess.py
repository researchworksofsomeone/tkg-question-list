# ======================================================================================================
# DOMAIN 1: CHESS (Lichess, CC0) - the exact-law microscope. Standard chess and 8 variants.
# Item = one move (s, a, s'). Block = one game. Patterns G1 square / G2 displacement / G3 ray (colour-mirrored).
# ======================================================================================================
import chess
import chess.pgn
import chess.variant

CHESS_SYSTEMS = ("standard", "antichess", "atomic", "chess960", "crazyhouse", "horde", "kingOfTheHill",
                 "racingKings", "threeCheck")
_PGN_VARIANT_NAME = {"standard": "Standard", "antichess": "Antichess", "atomic": "Atomic", "chess960": "Chess960",
                     "crazyhouse": "Crazyhouse", "horde": "Horde", "kingOfTheHill": "King of the Hill",
                     "racingKings": "Racing Kings", "threeCheck": "Three-check"}
N_STATE = 82          # 64 squares + 18 extra tokens
STATE_VOCAB = 16
PIECE_CTRL = 7        # one-hot piece type (6) + drop


def lichess_month_urls(system, max_months=24):
    """Newest-first monthly dump URLs from <system>/list.txt (the standard list exists too)."""
    lst = f"https://database.lichess.org/{system}/list.txt"
    with open_url_stream(lst) as r:
        urls = [u.strip() for u in r.read().decode().splitlines() if u.strip().endswith(".pgn.zst")]
    urls.sort(reverse=True)
    return urls[:max_months]


def iter_pgn_texts(url, max_games, log_every=50_000):
    """Stream a .pgn.zst over HTTP, decompressing on the fly; yields one game's PGN text at a time.
    Only the bytes needed for max_games are downloaded (the standard monthly file is ~30 GB; we never store it)."""
    import zstandard
    n = 0
    with open_url_stream(url) as raw:
        rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", errors="replace")
        buf = []
        seen_moves = False
        for line in rd:
            if line.startswith("[Event ") and seen_moves:
                yield "".join(buf)
                n += 1
                if n % log_every == 0:
                    log(f"    streamed {n:,} games from {os.path.basename(url)}")
                if n >= max_games:
                    return
                buf, seen_moves = [], False
            buf.append(line)
            if line.strip() and not line.startswith("["):
                seen_moves = True
        if buf and seen_moves and n < max_games:
            yield "".join(buf)


def encode_state(b):
    t = np.zeros(N_STATE, np.uint8)
    for sq, p in b.piece_map().items():
        t[sq] = p.piece_type + (6 if p.color == chess.BLACK else 0)
    t[64] = 1 if b.turn == chess.WHITE else 0
    cr = b.castling_rights
    t[65] = bool(cr & chess.BB_H1)
    t[66] = bool(cr & chess.BB_A1)
    t[67] = bool(cr & chess.BB_H8)
    t[68] = bool(cr & chess.BB_A8)
    t[69] = (chess.square_file(b.ep_square) + 1) if b.ep_square is not None else 0
    pockets = getattr(b, "pockets", None)
    if pockets is not None:
        for i, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
            t[70 + i] = min(pockets[chess.WHITE].count(pt), 15)
            t[75 + i] = min(pockets[chess.BLACK].count(pt), 15)
    rc = getattr(b, "remaining_checks", None)
    if rc is not None:
        t[80] = min(rc[chess.WHITE], 15)
        t[81] = min(rc[chess.BLACK], 15)
    return t


def encode_move(m):
    if m.drop:
        return (64, m.to_square, m.drop)
    return (m.from_square, m.to_square, m.promotion or 0)


def move_patterns(b, m):
    """(G1, G2, G3) hashes and control values. Colour mirroring: Black's moves are seen from Black's side."""
    col = b.turn
    if m.drop:
        to = m.to_square if col else chess.square_mirror(m.to_square)
        g1 = ("drop", m.drop, to)
        g2 = ("drop", m.drop, chess.square_rank(to))   # translation along a rank; rank matters for pawns
        g3 = ("drop", m.drop)
        ctrl = (6, 0, 0, 0, 0, 0)
        return h64(g1), h64(g2), h64(g3), ctrl
    p = b.piece_at(m.from_square)
    pt = p.piece_type if p else 0
    fs, ts = m.from_square, m.to_square
    if not col:
        fs, ts = chess.square_mirror(fs), chess.square_mirror(ts)
    fx, fy, tx, ty = chess.square_file(fs), chess.square_rank(fs), chess.square_file(ts), chess.square_rank(ts)
    dx, dy = tx - fx, ty - fy
    cap = b.is_capture(m)
    ep = b.is_en_passant(m)
    cas = b.is_castling(m)
    promo = m.promotion or 0
    g = max(abs(dx), abs(dy))
    ux, uy = (dx // g if g else 0), (dy // g if g else 0)
    g1 = (pt, fs, ts, promo, cap, ep, cas)
    g2 = (pt, dx, dy, promo, cap, ep, cas)
    g3 = (pt, ux, uy, promo != 0, cap, ep, cas)
    path = len(chess.SquareSet.between(m.from_square, m.to_square))
    ctrl = (pt - 1, g, path, int(cap), int(cas) * 1 + int(ep) * 2 + int(promo != 0) * 4, 0)
    return h64(g1), h64(g2), h64(g3), ctrl


def _items_from_board_move(b, m):
    s = encode_state(b)
    a = encode_move(m)
    g1, g2, g3, ctrl = move_patterns(b, m)
    npieces = len(b.piece_map())
    b.push(m)
    s2 = encode_state(b)
    return s, a, s2, (g1, g2, g3), ctrl[:5] + (npieces,)


def parse_game_texts(texts):
    """Worker: list of PGN texts -> arrays (games with parsing errors are skipped and counted)."""
    S, A, S2, P, C, G, PLY = [], [], [], [], [], [], []
    bad = 0
    for gi, txt in texts:
        try:
            game = chess.pgn.read_game(io.StringIO(txt))
            if game is None or game.errors:
                bad += 1
                continue
            b = game.board()
            for ply, m in enumerate(game.mainline_moves()):
                s, a, s2, pat, ctrl = _items_from_board_move(b, m)
                S.append(s); A.append(a); S2.append(s2); P.append(pat); C.append(ctrl); G.append(gi); PLY.append(ply)
        except Exception:  # noqa: BLE001
            bad += 1
    if not S:
        return None, bad
    return dict(S=np.array(S, np.uint8), A=np.array(A, np.uint8), S2=np.array(S2, np.uint8),
                pat=np.array(P, np.int64), ctrl=np.array(C, np.int16), block=np.array(G, np.int64),
                ply=np.array(PLY, np.int16)), bad


def random_play_items(system, n_positions, seed, moves_per_pos=8, min_ply=4, max_ply=80):
    """The off-distribution world: legal moves (chosen uniformly) from positions reached by random legal play."""
    rng = random.Random(seed)
    out = []
    VB = chess.variant.find_variant(_PGN_VARIANT_NAME[system]) if system not in ("standard", "chess960") else None
    for i in range(n_positions):
        if system == "chess960":
            b = chess.Board.from_chess960_pos(rng.randrange(960))
        elif VB is not None:
            b = VB()
        else:
            b = chess.Board()
        target = rng.randint(min_ply, max_ply)
        ok = True
        for _ in range(target):
            if b.is_game_over() or b.is_variant_end():
                ok = False
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not ok or b.is_game_over() or b.is_variant_end():
            continue
        legal = list(b.legal_moves)
        for m in rng.sample(legal, min(moves_per_pos, len(legal))):
            bb = b.copy(stack=False)
            out.append((i,) + _items_from_board_move(bb, m))
    if not out:
        return None
    return dict(S=np.array([o[1] for o in out], np.uint8), A=np.array([o[2] for o in out], np.uint8),
                S2=np.array([o[3] for o in out], np.uint8), pat=np.array([o[4] for o in out], np.int64),
                ctrl=np.array([o[5] for o in out], np.int16), block=np.array([o[0] for o in out], np.int64),
                ply=np.zeros(len(out), np.int16))


def _concat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def merge_shards(files, folder):
    """Concatenate npz shards into one .npy per array, written through memory maps (low RAM)."""
    os.makedirs(folder, exist_ok=True)
    if not files:
        return
    with np.load(files[0]) as z0:
        keys = list(z0.keys())
        meta = {k: (z0[k].dtype, z0[k].shape[1:]) for k in keys}
    lens = []
    for f in files:
        with np.load(f) as z:
            lens.append(len(z[keys[0]]))
    N = int(sum(lens))
    outs = {k: np.lib.format.open_memmap(os.path.join(folder, f"{k}.npy"), mode="w+", dtype=meta[k][0],
                                         shape=(N,) + tuple(meta[k][1])) for k in keys}
    o = 0
    for f, n in zip(files, lens):
        with np.load(f) as z:
            for k in keys:
                outs[k][o:o + n] = z[k]
        o += n
    for v in outs.values():
        v.flush()
    del outs


def save_arrays(d, folder):
    os.makedirs(folder, exist_ok=True)
    for k, v in d.items():
        np.save(os.path.join(folder, f"{k}.npy"), v)


def load_arrays(folder, mmap=True):
    out = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith(".npy"):
            out[f[:-4]] = np.load(os.path.join(folder, f), mmap_mode="r" if mmap else None)
    return out


def build_chess_system(ctx, system, n_games, n_rand_positions, n_sel_positions, holdout_frac, workers):
    """Downloads (streams) Lichess games of one rule system, parses them in parallel, and writes
    data/chess/<system>/{pool,test_human,test_rand,sel}/*.npy . Returns a summary dict."""
    import multiprocessing as mp
    t0 = time.time()
    root = os.path.join(ctx.work, "data", "chess", system)
    urls = lichess_month_urls(system)
    log(f"  chess/{system}: {len(urls)} monthly dumps listed; streaming up to {n_games:,} games")
    texts, gi = [], 0
    for url in urls:
        for txt in iter_pgn_texts(url, n_games - gi):
            texts.append((gi, txt))
            gi += 1
        if gi >= n_games:
            break
    if gi < max(50, n_games // 20):
        raise RuntimeError(f"only {gi} games found for {system}; check the Lichess URLs in the log above")
    t_dl = time.time() - t0
    chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
    del texts
    shard_dir = os.path.join(root, "_shards")
    shutil.rmtree(shard_dir, ignore_errors=True)
    os.makedirs(shard_dir)
    n_hold = int(round(holdout_frac * gi))
    cut = gi - n_hold
    shards, bad, n_items = [], 0, 0

    def _keep(d):
        nonlocal n_items
        k = len(shards)
        for split, mask in (("pool", d["block"] < cut), ("test_human", d["block"] >= cut)):
            if mask.any():
                np.savez(os.path.join(shard_dir, f"{k:05d}_{split}.npz"), **{a: v[mask] for a, v in d.items()})
        shards.append(k)
        n_items += len(d["block"])

    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for d, nb in pool.imap(parse_game_texts, chunks, chunksize=1):
                bad += nb
                if d is not None:
                    _keep(d)
    else:
        for c in chunks:
            d, nb = parse_game_texts(c)
            bad += nb
            if d is not None:
                _keep(d)
    del chunks
    trim_ram()
    for split in ("pool", "test_human"):
        files = sorted(f for f in os.listdir(shard_dir) if f.endswith(f"_{split}.npz"))
        merge_shards([os.path.join(shard_dir, f) for f in files], os.path.join(root, split))
    shutil.rmtree(shard_dir, ignore_errors=True)
    rnd = random_play_items(system, n_rand_positions, seed=1000 + CHESS_SYSTEMS.index(system))
    save_arrays(rnd, os.path.join(root, "test_rand"))
    sel = random_play_items(system, n_sel_positions, seed=5000 + CHESS_SYSTEMS.index(system))
    save_arrays(sel, os.path.join(root, "sel"))
    t_all = time.time() - t0
    return dict(system=system, games=gi, games_pool=cut, games_test=n_hold, bad_games=bad, items=n_items,
                rand_items=int(len(rnd["block"])), sel_items=int(len(sel["block"])),
                seconds_stream=t_dl, seconds_total=t_all, games_per_s=gi / max(t_all, 1e-9),
                urls_used=urls[:3], disk_gb=dir_size_gb(root))
