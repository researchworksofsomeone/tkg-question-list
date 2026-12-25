"""Offline stand-ins for the notebook test (the real hosts are not reachable from this sandbox).
Chess: random legal games in real PGN (standard, atomic). Rivers: Caravan-shaped tar.gz. Air: UCI-shaped nested zip.
Chemistry uses the REAL USPTO-MIT archive."""
import os, io, sys, json, random, tarfile, zipfile, datetime
import numpy as np, chess, chess.pgn, chess.variant, zstandard

OUT = sys.argv[1]; USPTO = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(0)
urlmap = {}

def games(variant, n):
    buf = io.StringIO()
    for i in range(n):
        b = chess.variant.find_variant(variant)() if variant != "Standard" else chess.Board()
        g = chess.pgn.Game.from_board(b)
        g.headers["Event"] = "Rated Blitz game"; g.headers["Variant"] = variant
        node = g
        for _ in range(rng.randint(20, 120)):
            if b.is_game_over() or b.is_variant_end():
                break
            m = rng.choice(list(b.legal_moves)); b.push(m); node = node.add_variation(m)
        print(g, file=buf, end="\n\n")
    return buf.getvalue().encode()

for sysname, var in (("standard", "Standard"), ("atomic", "Atomic")):
    f = os.path.join(OUT, f"lichess_db_{sysname}_rated_2026-10.pgn.zst")
    open(f, "wb").write(zstandard.ZstdCompressor().compress(games(var, 320)))
    url = f"https://database.lichess.org/{sysname}/lichess_db_{sysname}_rated_2026-10.pgn.zst"
    lst = os.path.join(OUT, f"{sysname}_list.txt"); open(lst, "w").write(url + "\n")
    urlmap[f"https://database.lichess.org/{sysname}/list.txt"] = lst
    urlmap[url] = f

# ---- Caravan-shaped archive
from importlib import util
dyn = ["total_precipitation_sum", "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max", "potential_evaporation_sum",
       "surface_net_solar_radiation_mean", "snow_depth_water_equivalent_mean", "dewpoint_temperature_2m_mean",
       "surface_pressure_mean", "u_component_of_wind_10m_mean", "v_component_of_wind_10m_mean", "volumetric_soil_water_layer_1_mean"]
stat = ["p_mean", "pet_mean", "aridity", "frac_snow", "moisture_index", "seasonality", "high_prec_freq", "high_prec_dur", "low_prec_freq", "low_prec_dur"]
days = [datetime.date(1980, 10, 1) + datetime.timedelta(d) for d in range((datetime.date(2010, 1, 1) - datetime.date(1980, 10, 1)).days)]
tgz = os.path.join(OUT, "Caravan-csv.tar.gz")
nr = np.random.default_rng(1)
with tarfile.open(tgz, "w:gz") as tar:
    def add(name, text):
        b = text.encode(); ti = tarfile.TarInfo(name); ti.size = len(b); tar.addfile(ti, io.BytesIO(b))
    for sub, nb in (("camels", 24), ("camelsgb", 8)):
        arows = ["gauge_id," + ",".join(stat)]
        for k in range(nb):
            gid = f"{sub}_{k:08d}"
            T = len(days); doy = np.array([d.timetuple().tm_yday for d in days])
            wet = 1 + k % 4
            P = nr.gamma(0.6, 3 * wet, T) * (nr.random(T) < 0.4)
            Tm = 10 + 12 * np.sin(2 * np.pi * (doy - 100) / 365) + nr.normal(0, 3, T) - (k % 3) * 4
            S = 0.0; q = np.zeros(T)
            for t in range(T):
                S = 0.97 * S + P[t]; q[t] = 0.05 * S + 0.3 * P[t]
            q += nr.normal(0, 0.1, T); q = np.clip(q, 0, None)
            if k % 5 == 0: q[:400] = np.nan
            X = np.stack([P, Tm, Tm - 4, Tm + 4] + [nr.normal(0, 1, T) for _ in range(8)], 1)
            lines = ["date," + ",".join(dyn) + ",streamflow"]
            for t in range(T):
                lines.append(days[t].isoformat() + "," + ",".join(f"{v:.3f}" for v in X[t]) + ("," if np.isnan(q[t]) else f",{q[t]:.3f}"))
            add(f"Caravan/timeseries/csv/{sub}/{gid}.csv", "\n".join(lines) + "\n")
            arows.append(gid + "," + ",".join(f"{v:.3f}" for v in nr.normal(wet, 1, len(stat))))
        add(f"Caravan/attributes/{sub}/attributes_caravan_{sub}.csv", "\n".join(arows) + "\n")
urlmap["https://zenodo.org/records/15530022/files/Caravan-csv.tar.gz?download=1"] = tgz

# ---- UCI Beijing-shaped nested zip
st = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
hours = [datetime.datetime(2013, 3, 1) + datetime.timedelta(hours=h) for h in range(int((datetime.datetime(2017, 3, 1) - datetime.datetime(2013, 3, 1)).total_seconds() // 3600))]
dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
inner = io.BytesIO()
with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as zi:
    for si, s in enumerate(st):
        T = len(hours); pm = np.zeros(T); x = 50.0
        wd = nr.integers(0, 16, T); ws = nr.gamma(2, 1, T)
        temp = 12 + 14 * np.sin(2 * np.pi * (np.arange(T) / 24 - 100) / 365) + nr.normal(0, 2, T)
        dew = temp - nr.gamma(2, 3, T)
        for t in range(T):
            x = 0.95 * x + 4 + 6 * (wd[t] in (6, 7, 8, 9)) - 2 * ws[t] + nr.normal(0, 6) + si
            pm[t] = max(x, 3)
        rows = ["No,year,month,day,hour,PM2.5,PM10,SO2,NO2,CO,O3,TEMP,PRES,DEWP,RAIN,wd,WSPM,station"]
        for t, h in enumerate(hours):
            pmv = "NA" if nr.random() < 0.01 else f"{pm[t]:.0f}"
            rows.append(f"{t+1},{h.year},{h.month},{h.day},{h.hour},{pmv},{pm[t]*1.3:.0f},5,40,800,50,{temp[t]:.1f},1010,{dew[t]:.1f},0,{dirs[wd[t]]},{ws[t]:.1f},{s}")
        zi.writestr(f"PRSA_Data_20130301-20170228/PRSA_Data_{s}_20130301-20170228.csv", "\n".join(rows) + "\n")
bj = os.path.join(OUT, "beijing.zip")
with zipfile.ZipFile(bj, "w") as zo:
    zo.writestr("PRSA2017_Data_20130301-20170228.zip", inner.getvalue())
urlmap["https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"] = bj
urlmap["https://raw.githubusercontent.com/wengong-jin/nips17-rexgen/master/USPTO/data.zip"] = USPTO
json.dump(urlmap, open(os.path.join(OUT, "urlmap.json"), "w"), indent=1)
print("ok", {k: os.path.getsize(v) // 1000 for k, v in urlmap.items()})
