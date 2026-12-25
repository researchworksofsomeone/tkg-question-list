# ======================================================================================================
# DOMAIN 4: CHEMISTRY. USPTO-MIT (479k real, atom-mapped patent reactions; Jin et al. 2017).
# Item = one reaction: reactants+reagents (input) -> major product (outcome). Block = one reaction.
# Patterns = the reaction-centre environment at radius 2 (G1), 1 (G2) and 0 (G3), from the atom maps.
# ======================================================================================================
USPTO_MIT_URL = "https://raw.githubusercontent.com/wengong-jin/nips17-rexgen/master/USPTO/data.zip"
SMI_REGEX = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"


def _rd():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def _env_sig(Chem, mol, centers_map, r):
    idx_of = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    seeds = [idx_of[m] for m in centers_map if m in idx_of]
    if not seeds:
        return ""
    keep, frontier = set(seeds), set(seeds)
    for _ in range(r):
        nxt = set()
        for i in frontier:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() not in keep:
                    nxt.add(nb.GetIdx())
        keep |= nxt
        frontier = nxt
    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        a.SetIsotope(1 if a.GetIdx() in seeds else 0)
        a.SetAtomMapNum(0)
    return Chem.MolFragmentToSmiles(m, atomsToUse=sorted(keep), canonical=True, isomericSmiles=True, allHsExplicit=True)


def _clean_smiles(Chem, mol):
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def parse_reactions(lines):
    """Worker: USPTO-MIT lines 'mapped_rxn edits' -> list of (src, tgt, g1, g2, g3, ctrl) or None."""
    Chem = _rd()
    out = []
    for line in lines:
        try:
            rxn, edits = line.split()
            rs, ps = rxn.split(">>")
            centers = set()
            n_edit = 0
            for e in edits.split(";"):
                a, b = e.split("-")[:2]
                centers.add(int(a))
                centers.add(int(float(b)))
                n_edit += 1
            rm, pm = Chem.MolFromSmiles(rs), Chem.MolFromSmiles(ps)
            if rm is None or pm is None:
                out.append(None)
                continue
            sig = [_env_sig(Chem, rm, centers, r) + ">>" + _env_sig(Chem, pm, centers, r) for r in (2, 1, 0)]
            src, tgt = _clean_smiles(Chem, rm), _clean_smiles(Chem, pm)
            ctrl = (pm.GetNumHeavyAtoms(), n_edit, len(rs.split(".")), len(smiles_tokens(src)), pm.GetRingInfo().NumRings())
            out.append((src, tgt, sig[0], sig[1], sig[2], ctrl))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def build_uspto(ctx, workers):
    """data/chem/{pool,test,sel}.npz with src/tgt strings, pattern hashes, controls, strata (G3 class)."""
    import multiprocessing as mp
    root = os.path.join(ctx.work, "data", "chem")
    if all(os.path.exists(os.path.join(root, f"{s}.npz")) for s in ("pool", "test", "sel")):
        return dict(cached=True)
    t0 = time.time()
    z = download(USPTO_MIT_URL, os.path.join(ctx.work, "downloads", "uspto_mit.zip"), expect_min_bytes=1 << 20)
    with zipfile.ZipFile(z) as zf:
        raw = {s: zf.read(f"data/{s}.txt").decode().splitlines() for s in ("train", "valid", "test")}
    summary = {}
    g3_counts = None
    for split, name in (("train", "pool"), ("test", "test"), ("valid", "sel")):
        lines = raw[split]
        cap = ctx.cfg["chem"].get("max_reactions", {}).get(name)
        if cap:
            lines = lines[:cap]
        chunks = [lines[i:i + 2000] for i in range(0, len(lines), 2000)]
        res = []
        if workers > 1:
            with mp.get_context("fork").Pool(workers) as pool:
                for r in pool.imap(parse_reactions, chunks):
                    res.extend(r)
        else:
            for c in chunks:
                res.extend(parse_reactions(c))
        okm = [r is not None for r in res]
        res = [r for r in res if r is not None]
        src = np.array([r[0] for r in res])
        tgt = np.array([r[1] for r in res])
        pat = np.stack([h64_array([r[2] for r in res]), h64_array([r[3] for r in res]), h64_array([r[4] for r in res])], 1)
        ctrl = np.array([r[5] for r in res], np.float32)
        if g3_counts is None:  # strata = the 20 most common radius-0 reaction centres in the pool, else 'other'
            u, c = np.unique(pat[:, 2], return_counts=True)
            g3_counts = u[np.argsort(-c)[:20]]
        strata = np.where(np.isin(pat[:, 2], g3_counts), np.searchsorted(np.sort(g3_counts), pat[:, 2]), 20)
        os.makedirs(root, exist_ok=True)
        np.savez(os.path.join(root, f"{name}.npz"), src=src, tgt=tgt, pat=pat, ctrl=ctrl, strata=strata.astype(np.int16),
                 block=np.arange(len(src), dtype=np.int64))
        summary[name] = dict(n=int(len(src)), failed=int(len(okm) - sum(okm)),
                             distinct=[int(len(np.unique(pat[:, k]))) for k in range(3)])
    summary["seconds"] = time.time() - t0
    return summary


def load_chem(ctx, name):
    z = np.load(os.path.join(ctx.work, "data", "chem", f"{name}.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def smiles_tokens(s):
    return re.findall(SMI_REGEX, s)


def canon(smi):
    Chem = _rd()
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:  # noqa: BLE001
        return None
