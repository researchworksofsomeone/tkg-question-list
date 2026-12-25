# ======================================================================================================
# DOMAINS 2 and 3: ENVIRONMENT. Rivers (Caravan: CAMELS-US + CAMELS-GB, daily rainfall-runoff) and air
# (Beijing 12-station hourly PM2.5). Item = one forecast (unit u, time t). Pattern = the weather regime of the
# inputs at t, at three granularities: G1 (this unit, regime), G2 (this unit's cluster, regime), G3 (regime).
# ======================================================================================================
import csv as _csv

CARAVAN_CSV_URL = "https://zenodo.org/records/15530022/files/Caravan-csv.tar.gz?download=1"
BEIJING_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
HYDRO_DYN_WANT = ("total_precipitation_sum", "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
                  "potential_evaporation_sum", "surface_net_solar_radiation_mean", "snow_depth_water_equivalent_mean",
                  "dewpoint_temperature_2m_mean", "surface_pressure_mean", "u_component_of_wind_10m_mean",
                  "v_component_of_wind_10m_mean", "volumetric_soil_water_layer_1_mean")
HYDRO_STATIC_WANT = ("p_mean", "pet_mean", "aridity", "frac_snow", "moisture_index", "seasonality", "high_prec_freq",
                     "high_prec_dur", "low_prec_freq", "low_prec_dur")


def _kmeans(X, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C


def _assign(X, C):
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)


# ----------------------------------------------------------------------------------------------- rivers
def build_caravan(ctx, subsets=("camels", "camelsgb")):
    """Downloads Caravan-csv.tar.gz once (29 GB, resumable), keeps only the requested subsets as compact
    float32 arrays (data/hydro/caravan_<subset>.npz, a few hundred MB each), then deletes the archive."""
    import pandas as pd
    t0 = time.time()
    root = os.path.join(ctx.work, "data", "hydro")
    os.makedirs(root, exist_ok=True)
    targets = {s: os.path.join(root, f"caravan_{s}.npz") for s in subsets}
    if all(os.path.exists(p) for p in targets.values()):
        return dict(cached=True)
    tgz = os.path.join(ctx.work, "downloads", "Caravan-csv.tar.gz")
    need = ctx.cfg["disk_need_gb"]["hydro"]
    if disk_free_gb(ctx.work) < need and not os.path.exists(tgz):
        raise RuntimeError(f"need ~{need} GB free disk for the Caravan archive, have {disk_free_gb(ctx.work):.0f} GB")
    download(CARAVAN_CSV_URL, tgz, expect_min_bytes=1 << 30)
    ts = {s: {} for s in subsets}
    cols_of = {}
    attrs = {s: [] for s in subsets}
    with tarfile.open(tgz, "r|gz") as tar:
        for mem in tar:
            if not mem.isfile():
                continue
            name = "/" + mem.name.lstrip("./")
            for s in subsets:
                if f"/timeseries/csv/{s}/" in name and name.endswith(".csv"):
                    df = pd.read_csv(io.BytesIO(tar.extractfile(mem).read()))
                    gid = os.path.basename(name)[:-4]
                    if s not in cols_of:
                        cols_of[s] = list(df.columns)
                    keep = [c for c in HYDRO_DYN_WANT if c in df.columns]
                    ts[s][gid] = (df["date"].astype(str).to_numpy(), df[keep].to_numpy(np.float32),
                                  df["streamflow"].to_numpy(np.float32) if "streamflow" in df.columns
                                  else np.full(len(df), np.nan, np.float32), keep)
                    del df
                elif f"/attributes/{s}/" in name and name.endswith(".csv"):
                    attrs[s].append(pd.read_csv(io.BytesIO(tar.extractfile(mem).read())))
    summary = {}
    for s in subsets:
        if not ts[s]:
            raise RuntimeError(f"no time series for subset {s} found in the archive")
        gids = sorted(ts[s])
        cols0 = cols_of[s]
        dyn_cols = [c for c in HYDRO_DYN_WANT if c in cols0]
        missing = [c for c in ("total_precipitation_sum", "temperature_2m_mean", "streamflow") if c not in cols0]
        if missing:
            raise RuntimeError(f"Caravan columns missing {missing}; available: {cols0}")
        gids = [g for g in gids if ts[s][g][3] == dyn_cols]   # basins with the full column set
        dates = sorted(set().union(*[set(ts[s][g][0]) for g in gids]))
        dix = {d: i for i, d in enumerate(dates)}
        U, T = len(gids), len(dates)
        dyn = np.full((U, T, len(dyn_cols)), np.nan, np.float32)
        q = np.full((U, T), np.nan, np.float32)
        for u, g in enumerate(gids):
            dd, xx, qq, _ = ts[s][g]
            ii = np.array([dix[d] for d in dd])
            dyn[u, ii] = xx
            q[u, ii] = qq
        A = None
        for a in attrs[s]:
            if "gauge_id" not in a.columns:
                continue
            A = a if A is None else A.merge(a, on="gauge_id", how="outer")
        static_cols = [c for c in HYDRO_STATIC_WANT if A is not None and c in A.columns]
        st = np.full((U, len(static_cols)), np.nan, np.float32)
        if A is not None and static_cols:
            A = A.set_index(A["gauge_id"].astype(str))
            for u, g in enumerate(gids):
                if g in A.index:
                    st[u] = A.loc[g, static_cols].to_numpy(np.float32)
        np.savez(targets[s], dyn=dyn, q=q, static=st, gauge=np.array(gids), dates=np.array(dates),
                 dyn_cols=np.array(dyn_cols), static_cols=np.array(static_cols))
        summary[s] = dict(basins=U, days=T, dyn_cols=dyn_cols, static_cols=static_cols, first=dates[0], last=dates[-1],
                          mb=os.path.getsize(targets[s]) / 1e6, q_missing_frac=float(np.isnan(q).mean()))
        del dyn, q
        ts[s] = None
        trim_ram()
    os.remove(tgz)
    summary["seconds"] = time.time() - t0
    return summary


# ----------------------------------------------------------------------------------------------- air
def build_beijing(ctx):
    """UCI 501 (CC BY 4.0): 12 stations, hourly, 2013-03-01 .. 2017-02-28 -> data/air/beijing.npz."""
    root = os.path.join(ctx.work, "data", "air")
    out = os.path.join(root, "beijing.npz")
    if os.path.exists(out):
        return dict(cached=True)
    z = download(BEIJING_URL, os.path.join(ctx.work, "downloads", "beijing.zip"), expect_min_bytes=1 << 20)
    tables = {}

    def _read_zip(zf):
        for nm in zf.namelist():
            if nm.endswith(".zip"):
                with zf.open(nm) as f:
                    _read_zip(zipfile.ZipFile(io.BytesIO(f.read())))
            elif nm.endswith(".csv") and "PRSA_Data_" in nm:
                with zf.open(nm) as f:
                    rows = list(_csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
                tables[rows[0]["station"]] = rows

    with zipfile.ZipFile(z) as zf:
        _read_zip(zf)
    if len(tables) < 10:
        raise RuntimeError(f"expected 12 station files in the UCI archive, found {len(tables)}")
    stations = sorted(tables)
    num = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    T = len(tables[stations[0]])
    X = np.full((len(stations), T, len(num) + 2), np.nan, np.float32)
    stamp = []
    for u, s in enumerate(stations):
        rows = tables[s]
        for t, r in enumerate(rows[:T]):
            for j, c in enumerate(num):
                v = r.get(c, "NA")
                X[u, t, j] = float(v) if v not in ("NA", "", None) else np.nan
            wd = r.get("wd", "NA")
            if wd in dirs:
                ang = dirs.index(wd) * np.pi / 8
                X[u, t, len(num)] = np.sin(ang)
                X[u, t, len(num) + 1] = np.cos(ang)
            if u == 0:
                stamp.append((int(r["year"]), int(r["month"]), int(r["day"]), int(r["hour"])))
    # short gaps (<= 6 h) are interpolated linearly; longer gaps stay NaN and their windows are skipped
    for u in range(X.shape[0]):
        for j in range(X.shape[2]):
            x = X[u, :, j]
            nan = np.isnan(x)
            if nan.all() or not nan.any():
                continue
            idx = np.arange(len(x))
            run_start = np.where(nan & ~np.r_[False, nan[:-1]])[0]
            run_end = np.where(nan & ~np.r_[nan[1:], False])[0]
            fill = np.interp(idx, idx[~nan], x[~nan])
            for a, b in zip(run_start, run_end):
                if b - a + 1 <= 6 and a > 0 and b < len(x) - 1:
                    x[a:b + 1] = fill[a:b + 1]
            X[u, :, j] = x
    np.savez(out, X=X, stations=np.array(stations), cols=np.array(num + ["wd_sin", "wd_cos"]), stamp=np.array(stamp, np.int16))
    return dict(stations=stations, hours=T, nan_frac_pm25=float(np.isnan(X[:, :, 0]).mean()))


# ----------------------------------------------------------------------------------------------- items
class TSData:
    """Common container for the two environmental domains. dyn: (U, T, F) inputs; tgt: (U, T) target series;
    static: (U, S); dates: per-time (year, month, day[, hour]); items are (u, t) pairs."""

    def __init__(self, name, dyn, tgt, static, times, unit_names, L, H, step):
        self.name, self.dyn, self.tgt, self.static, self.times = name, dyn, tgt, static, times
        self.units, self.L, self.H, self.step = unit_names, L, H, step


def load_hydro(ctx, subset):
    z = np.load(os.path.join(ctx.work, "data", "hydro", f"caravan_{subset}.npz"), allow_pickle=False)
    dates = z["dates"].astype(str)
    ymd = np.array([[int(d[:4]), int(d[5:7]), int(d[8:10])] for d in dates], np.int32)
    return TSData(f"hydro_{subset}", z["dyn"], z["q"], z["static"], ymd, z["gauge"].astype(str), L=365, H=1, step=1), \
        list(z["dyn_cols"].astype(str)), list(z["static_cols"].astype(str))


def load_air(ctx):
    z = np.load(os.path.join(ctx.work, "data", "air", "beijing.npz"))
    X = z["X"]
    stamp = z["stamp"].astype(np.int32)
    tgt = np.log1p(np.clip(X[:, :, 0], 0, None))
    static = np.zeros((X.shape[0], 0), np.float32)
    return TSData("air_beijing", X, tgt, static, stamp, z["stations"].astype(str), L=48, H=24, step=3), list(z["cols"].astype(str))


def valid_items(D, units, t_lo, t_hi, need_target=True):
    """All (u, t) with a complete input window ending at t, t in [t_lo, t_hi), stepping by D.step, and
    (if need_target) a complete target. Returns int32 array (n, 2)."""
    out = []
    for u in units:
        x = D.dyn[u]
        bad = np.isnan(x).any(1).astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(bad)])
        ts = np.arange(max(t_lo, D.L - 1), min(t_hi, D.dyn.shape[1] - D.H), D.step)
        ok = (cs[ts + 1] - cs[ts + 1 - D.L]) == 0
        if need_target:
            if D.H == 1:
                ok &= np.isfinite(D.tgt[u, ts])
            else:
                tb = np.isnan(D.tgt[u]).astype(np.int32)
                ct = np.concatenate([[0], np.cumsum(tb)])
                ok &= (ct[ts + 1 + D.H] - ct[ts + 1]) == 0
        ts = ts[ok]
        out.append(np.stack([np.full(len(ts), u, np.int32), ts.astype(np.int32)], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int32)


def time_index(D, y0, m0, d0):
    t = D.times
    key = t[:, 0] * 10000 + t[:, 1] * 100 + t[:, 2]
    return int(np.searchsorted(key, y0 * 10000 + m0 * 100 + d0))


def hydro_regime(D, items, cols, thr):
    """Regime of each item from its inputs only: 3-day rain (5 bins), 30-day antecedent rain (3 bins),
    7-day temperature (<0, 0-10, >10 C) and season (4) -> 180 regimes. thr from the training pool."""
    P = D.dyn[:, :, cols.index("total_precipitation_sum")]
    Tm = D.dyn[:, :, cols.index("temperature_2m_mean")]
    u, t = items[:, 0], items[:, 1]
    p3 = P[u, t] + P[u, t - 1] + P[u, t - 2]
    a30 = np.zeros(len(t), np.float32)
    for k in range(3, 33):
        a30 += P[u, t - k]
    t7 = np.mean(np.stack([Tm[u, t - k] for k in range(7)]), 0)
    if thr is None:
        thr = dict(p3=np.quantile(p3, [0.5, 0.8, 0.95, 0.99]).tolist(), a30=np.quantile(a30, [1 / 3, 2 / 3]).tolist())
    b_p3 = np.digitize(p3, thr["p3"])
    b_a30 = np.digitize(a30, thr["a30"])
    b_t = np.digitize(t7, [0.0, 10.0])
    month = D.times[t, 1]
    season = ((month % 12) // 3).astype(np.int64)
    regime = ((b_p3 * 3 + b_a30) * 3 + b_t) * 4 + season
    doy = (month - 1) * 30.4 + D.times[t, 2]
    ctrl = np.stack([np.log1p(p3), np.log1p(a30), t7, np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)], 1)
    return regime.astype(np.int64), 180, thr, ctrl


def air_regime(D, items, cols, thr):
    """Wind sector (4), wind speed (3), dew-point depression (3), current PM2.5 (4), season (4) -> 576 regimes."""
    X = D.dyn
    u, t = items[:, 0], items[:, 1]
    j = {c: i for i, c in enumerate(cols)}
    ang = np.arctan2(X[u, t, j["wd_sin"]], X[u, t, j["wd_cos"]])
    sector = (((ang + np.pi / 4) % (2 * np.pi)) // (np.pi / 2)).astype(np.int64)
    ws = np.digitize(X[u, t, j["WSPM"]], [1.5, 3.0])
    dd = np.digitize(X[u, t, j["TEMP"]] - X[u, t, j["DEWP"]], [3.0, 10.0])
    pm = np.digitize(X[u, t, j["PM2.5"]], [35.0, 75.0, 150.0])
    season = ((D.times[t, 1] % 12) // 3).astype(np.int64)
    regime = (((sector * 3 + ws) * 3 + dd) * 4 + pm) * 4 + season
    hr = D.times[t, 3]
    ctrl = np.stack([np.log1p(np.clip(X[u, t, j["PM2.5"]], 0, None)), X[u, t, j["WSPM"]],
                     X[u, t, j["TEMP"]] - X[u, t, j["DEWP"]], X[u, t, j["TEMP"]],
                     np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1)
    return regime.astype(np.int64), 576, thr, ctrl


def ts_patterns(items, regime, R, cluster_of_unit):
    u = items[:, 0].astype(np.int64)
    g3 = regime
    g2 = 10_000_000 + cluster_of_unit[u].astype(np.int64) * R + regime
    g1 = 1_000_000_000 + u * R + regime
    return np.stack([g1, g2, g3], 1)
