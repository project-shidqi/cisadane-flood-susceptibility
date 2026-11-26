#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FSM_PIPELINE.py  -  Flood Susceptibility Mapping: SE vs RF vs GNB (DAS Cisadane)      [versi 3: dengan LOMPAT-TAHAPAN]
==============================================================================

CARA PAKAI
----------
  python FSM_PIPELINE.py                     # analisis 0, A-G, I  (tahapan yang sudah selesai otomatis DILOMPAT)
  python FSM_PIPELINE.py --maps              # + bagian H
  python FSM_PIPELINE.py --maps-only         # hanya bagian H (pakai checkpoint & model final yang sudah ada)
  python FSM_PIPELINE.py --extras-only       # hanya bagian I -> EXTRAS.xlsx (butuh checkpoint nested CV yang sudah ada)
  python FSM_PIPELINE.py --quick             # uji cepat (1 repeat, bootstrap kecil) -> folder OUT_DIR_quick
  python FSM_PIPELINE.py --assumptions-only  # hanya uji asumsi GNB + QC blok
  python FSM_PIPELINE.py --data=X.csv --out=FOLDER   # ganti data/folder keluaran tanpa edit script
  python FSM_PIPELINE.py --redo              # abaikan cache tahapan (laporan, tambahan, asumsi, peta); checkpoint & model tetap dipakai
  python FSM_PIPELINE.py --redo-maps         # hanya peta dihitung ulang
  python FSM_PIPELINE.py --fresh             # hapus checkpoint, model tersimpan & cache tahapan, mulai dari awal

"""
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from scipy.special import xlogy
from scipy.stats import gaussian_kde, kurtosis, norm, probplot, shapiro, skew
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (LeaveOneGroupOut, ParameterGrid,
                                     StratifiedGroupKFold)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =====================================================================
# 0. KONFIGURASI  (ubah bagian ini saja)
# =====================================================================
DATA_CSV = r"D:\THESIS\03. VERSI 3\DATA_SPATIAL_BLOCK.csv"
OUT_DIR = r"D:\THESIS\03. VERSI 3\07. JOURNAL"
MASTER_GRID = r"D:\THESIS\CISADANE\DEMNAS\DEM_CLIPPED.tif"      # grid acuan semua raster
DAS_SHP = r"D:\THESIS\CISADANE\DAS_CISADANE.shp"                # batas DAS (mask); None = tanpa mask

X_COL, Y_COL, TARGET = "X", "Y", "Banjir"

# --- Blok spasial ----------------------------------------------------
# "kmeans" : klaster k-means dari koordinat (N_BLOCKS blok)       <- dipakai (SUBBASINS_raw terlalu halus)
# "column" : pakai kolom BLOCK_COL (mis. SUBDAS); jika tak ada -> FALLBACK_BLOCK_COL
# "raster" : id basin dari raster BASIN_RASTER
BLOCK_METHOD = "kmeans"
N_BLOCKS = 25                   # 568 titik / 25 blok ~ 23 titik per blok
BLOCK_COL = "SUBDAS"
FALLBACK_BLOCK_COL = "FOLD"
BASIN_RASTER = None
MIN_BLOCK_POINTS = 10           # blok < ini digabung ke blok terdekat
LOGO_MAX_BLOCKS = 8             # blok <= ini -> leave-one-block-out (tanpa repeat)

# --- Fitur -------------------------------------------------------------
CAT_FEATURES = ["LC", "TANAH"]
CONT_FEATURES = ["CH10HARI", "ASPECT", "DIST_CONFLUENCE", "DIST_JALAN", "DIST_SUNGAI",
                 "ELEVATION", "SLOPE_PERCENT", "TWI", "NDBI", "NDVI"]
ROAD_FEATURE = "DIST_JALAN"     # fitur yang diganti/dibuang pada skenario sensitivitas
ROAD_SHP = r"D:\THESIS\CISADANE\JALAN.shp"   # polyline jalan -> dibuat otomatis kolom ROAD_DENS_*
ROAD_RADII = [500]              # meter; satu radius, ditetapkan DI MUKA
ROAD_DENS_COLS = [f"ROAD_DENS_{r}" for r in ROAD_RADII]
SCENARIOS = ["baseline", "no_road", "road_density"]   # skenario tanpa kolomnya dilewati
PRIMARY_SCENARIO = "baseline"   # skenario utama untuk laporan lengkap, model final & peta

# --- Pembanding BNPB / InaRISK ----------------------------------------
BNPB_COL = "BNPB"               # kolom di CSV kalau sudah ada
BNPB_SRC = r"D:\THESIS\03. VERSI 3\05. BNPB\SPATIAL BLOCK\BNPB.tif"   # str, atau list tile
# jika BNPB sudah sejajar dengan MASTER_GRID -> dipakai langsung; jika tidak -> otomatis
# di-reproject (bilinear) ke MASTER_GRID, tile digabung, nodata -> 0, clip 0-1, mask DAS.

# --- Desain validasi ---------------------------------------------------
K_OUTER = 5                     # jumlah fold luar
N_REPEATS = 3                   # pengulangan (acak ulang pembagian blok)
K_INNER = 4                     # fold dalam untuk seleksi fitur & tuning
BUFFER_M = 500                  # titik training dalam jarak ini dari titik test/validasi dibuang
SEED = 42
N_JOBS = -1

# --- Model --------------------------------------------------------------
N_BINS = 5                      # bin kuantil untuk SE
COMBO_SIZES = (3, 4, 5)         # ukuran kombinasi fitur yang dicari (exhaustive)
PARSIMONY_DELTA = 0.02          # naik ke ukuran lebih besar hanya jika dAUC inner >= ini
RF_SEARCH_PARAMS = dict(n_estimators=50, max_depth=None, min_samples_leaf=1, max_features="sqrt")
RF_GRID = dict(n_estimators=[100, 300], max_depth=[None, 5, 10], min_samples_leaf=[1, 2, 4],
               max_features=["sqrt", None])
GNB_GRID = dict(var_smoothing=list(np.logspace(-9, 0, 19)))
N_PERM_IMP = 10                 # permutasi untuk permutation importance di fold test

# --- Statistik -----------------------------------------------------------
N_BOOT = 2000
N_PERM_MORAN = 999
MORAN_K = 8
CORRELOGRAM_EDGES = [0, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
COMMON_SUPPORT_MIN_DIST = None  # None -> otomatis = jarak jalan minimum titik NON-banjir
ASSUMPTION_RHO = 0.5            # batas |Spearman| untuk "korelasi tinggi"

# --- Analisis tambahan (bagian I; murah, dari prediksi OOF) --------------
STRATA_COL = "DIST_SUNGAI"      # variabel untuk strata (cek InaRISK vs banjir sungai/genangan); None-kan kolom = lewati
STRATA_N = 4                    # jumlah strata kuantil (dipakai jika STRATA_EDGES None)
STRATA_EDGES = None             # atau daftar batas manual, mis. [0, 100, 250, 500, 1000, 1e9]
STRATA_MIN_PER_CLASS = 10       # AUC hanya dihitung jika tiap kelas >= ini titik di strata
FLOOD_TYPE_COL = None           # nama kolom jenis banjir di CSV (mis. "JENIS"); None = lewati
DUP_RADII = [1, 10, 50, 100]    # meter; cek pasangan titik berdekatan/kembar

# --- Peta (hanya --maps) --------------------------------------------------
RASTER_DIR = r"D:\THESIS\03. VERSI 3\00. RASTER"        # <FITUR>.tif untuk fitur statis
GEE_DIR = r"D:\THESIS\CISADANE\GEE"
DYNAMIC_FEATURES = {                                     # fitur tahunan ({year} diganti MAP_YEARS)
    "NDBI": os.path.join(GEE_DIR, "NDBI_{year}.tif"),
    "NDVI": os.path.join(GEE_DIR, "NDVI_{year}.tif"),
}
MAP_YEARS = [2024]
# LC & TANAH dirasterisasi dari shapefile (BUKAN dari LC.tif/TANAH.tif berisi nilai FR,
# karena nilai FR bergantung pada data training). Label di shapefile dicocokkan ke label CSV.
LC_SHP = {2020: r"D:\THESIS\CISADANE\KLHK2020.shp", 2021: r"D:\THESIS\CISADANE\KLHK2021.shp",
          2022: r"D:\THESIS\CISADANE\KLHK2022.shp", 2023: r"D:\THESIS\CISADANE\KLHK2023.shp",
          2024: r"D:\THESIS\CISADANE\KLHK2024.shp"}
TANAH_SHP = r"D:\THESIS\CISADANE\JENIS_TANAH.shp"
LC_FIELD = None                 # nama kolom label di shapefile; None -> dideteksi otomatis
TANAH_FIELD = None
ZONE_RASTER = None              # raster id zona untuk ringkasan prioritas (opsional)
ZONE_NAMES_CSV = None           # opsional: csv dengan kolom id,name
MAP_BATCH = 500_000
CLASS_BREAKS = [0.2, 0.4, 0.6, 0.8]
HIGH_THRESHOLD = 0.6            # kelas tinggi + sangat tinggi

# status internal (jangan diubah)
STATE = {}
CAT_LABELS = {}
CAT_CODES = {}
_M = None
FORCE = {"redo": False, "redo_maps": False}   # diatur dari argumen --redo / --redo-maps


# =====================================================================
# 1. UTILITAS
# =====================================================================
def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def kind_of(f):
    if f in CAT_FEATURES:
        return "cat"
    if f == "ASPECT":
        return "aspect"
    return "quant"


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _norm(v):
    return re.sub(r"[^a-z0-9]+", " ", str(v).casefold()).strip()


def _import_geo():
    try:
        import geopandas  # noqa: F401
        import rasterio  # noqa: F401
    except ImportError as e:
        raise ImportError("Butuh rasterio & geopandas:  pip install rasterio geopandas") from e


# =====================================================================
# 2. RASTER: GRID ACUAN, ALIGN, BNPB, ROAD DENSITY, LC/TANAH
# =====================================================================
def sample_raster(path, x, y):
    import rasterio
    with rasterio.open(path) as src:
        vals = np.array([v[0] for v in src.sample(zip(np.asarray(x), np.asarray(y)))], dtype=float)
        nd = src.nodata
    if nd is not None:
        vals[np.isclose(vals, nd)] = np.nan
    return vals


def master_info():
    global _M
    if _M is None:
        _import_geo()
        import rasterio
        if not os.path.exists(MASTER_GRID):
            raise FileNotFoundError(f"MASTER_GRID tidak ditemukan: {MASTER_GRID}")
        with rasterio.open(MASTER_GRID) as m:
            _M = dict(crs=m.crs, transform=m.transform, shape=(m.height, m.width), nodata=m.nodata)
    return _M


def _same_grid(src, M):
    return (src.crs == M["crs"] and (src.height, src.width) == M["shape"]
            and np.allclose(tuple(src.transform)[:6], tuple(M["transform"])[:6], atol=1e-6))


def read_aligned(path, M, resampling):
    """Baca raster ke grid MASTER (otomatis reproject jika tidak sejajar). Nodata -> NaN."""
    import rasterio
    from rasterio.warp import reproject
    with rasterio.open(path) as src:
        nd = src.nodata
        if _same_grid(src, M):
            a = src.read(1).astype(np.float32)
            if nd is not None:
                a[np.isclose(a, nd)] = np.nan
        else:
            log(f"  [align] {os.path.basename(path)} tidak sejajar dengan MASTER_GRID -> reproject")
            a = np.full(M["shape"], np.nan, dtype=np.float32)
            reproject(source=rasterio.band(src, 1), destination=a, src_transform=src.transform,
                      src_crs=src.crs, src_nodata=nd, dst_transform=M["transform"],
                      dst_crs=M["crs"], dst_nodata=np.nan, resampling=resampling)
    return a


def write_tif(path, arr, M, dtype="float32", nodata=-9999.0):
    import rasterio
    a = np.where(np.isnan(arr), nodata, arr) if np.dtype(dtype).kind == "f" else arr
    with rasterio.open(path, "w", driver="GTiff", height=M["shape"][0], width=M["shape"][1],
                       count=1, dtype=dtype, crs=M["crs"], transform=M["transform"],
                       nodata=nodata, compress="lzw") as dst:
        dst.write(a.astype(dtype), 1)


def das_inside(M):
    if not (DAS_SHP and os.path.exists(DAS_SHP)):
        return None
    import geopandas as gpd
    from rasterio import features as rfeat
    g = gpd.read_file(DAS_SHP).to_crs(M["crs"])
    return rfeat.geometry_mask(g.geometry, out_shape=M["shape"], transform=M["transform"], invert=True)


def _bnpb_sources():
    srcs = [BNPB_SRC] if isinstance(BNPB_SRC, str) else list(BNPB_SRC or [])
    return [p for p in srcs if p]


def prepare_bnpb():
    """Kembalikan path BNPB yang sudah sejajar dengan MASTER_GRID (membuatnya jika perlu)."""
    import rasterio
    from rasterio.enums import Resampling
    srcs = _bnpb_sources()
    miss = [p for p in srcs if not os.path.exists(p)]
    if not srcs or miss:
        log(f"  [PERINGATAN] BNPB tidak ditemukan: {miss or 'BNPB_SRC kosong'} -> pembanding BNPB dilewati")
        return None
    M = master_info()
    if len(srcs) == 1:
        with rasterio.open(srcs[0]) as s:
            if _same_grid(s, M):
                log("  BNPB sudah sejajar dengan MASTER_GRID -> dipakai langsung")
                return srcs[0]
    _out = os.path.join(OUT_DIR, "BNPB_ALIGNED.tif")
    _dep = srcs + [MASTER_GRID] + ([DAS_SHP] if DAS_SHP else [])
    if (not FORCE["redo"] and os.path.exists(_out)
            and all(os.path.exists(p) and os.path.getmtime(p) <= os.path.getmtime(_out) for p in _dep)):
        log("  [SKIP] BNPB_ALIGNED.tif sudah ada & lebih baru dari semua sumbernya -> dipakai")
        return _out
    log(f"  BNPB ({len(srcs)} file) -> reproject/merge ke MASTER_GRID (bilinear, nodata=0, clip 0-1)")
    acc = np.zeros(M["shape"], dtype=np.float32)
    for p in srcs:
        a = read_aligned(p, M, Resampling.bilinear)
        acc = np.fmax(acc, np.nan_to_num(a, nan=0.0))
    acc = np.clip(acc, 0.0, 1.0)
    ins = das_inside(M)
    if ins is not None:
        acc = np.where(ins, acc, np.nan)
        log("  BNPB di-mask dengan batas DAS (di luar DAS = nodata)")
    out = os.path.join(OUT_DIR, "BNPB_ALIGNED.tif")
    write_tif(out, acc, M)
    log(f"  BNPB_ALIGNED.tif ditulis -> {out}")
    return out


def ensure_road_density(df):
    """Buat raster & kolom ROAD_DENS_<r> dari ROAD_SHP bila belum ada di CSV."""
    need = [c for c in ROAD_DENS_COLS if c not in df.columns]
    if not need:
        return df
    if not (ROAD_SHP and os.path.exists(ROAD_SHP)):
        log(f"  [PERINGATAN] Kolom {need} tidak ada & ROAD_SHP tidak ditemukan -> skenario road_density dilewati")
        return df
    _import_geo()
    import geopandas as gpd
    from rasterio import features as rfeat
    from scipy.ndimage import uniform_filter
    M = master_info()
    res = abs(M["transform"].a)
    burned = None
    for r in ROAD_RADII:
        col = f"ROAD_DENS_{r}"
        if col not in need:
            continue
        out = os.path.join(OUT_DIR, f"{col}.tif")
        if not os.path.exists(out):
            if burned is None:
                log("  Road density: rasterisasi jalan ke MASTER_GRID")
                roads = gpd.read_file(ROAD_SHP).to_crs(M["crs"])
                burned = rfeat.rasterize(((g, 1) for g in roads.geometry if g is not None and not g.is_empty),
                                         out_shape=M["shape"], transform=M["transform"], fill=0,
                                         all_touched=True, dtype="uint8").astype("float32")
            w = int(round(2 * r / res)) | 1
            dens = (uniform_filter(burned, size=w, mode="nearest") / res * 1000.0).astype("float32")
            write_tif(out, dens, M)      # ~ km jalan per km2 (indeks relatif, jendela persegi)
            log(f"  {out} ditulis")
        df[col] = sample_raster(out, df[X_COL], df[Y_COL])
        log(f"  kolom {col} ditambahkan ({int(df[col].isna().sum())} NaN)")
    df.to_csv(os.path.join(OUT_DIR, "DATA_WITH_ROAD_DENSITY.csv"), index=False)
    return df


def feature_path(f, year):
    if f in DYNAMIC_FEATURES:
        return DYNAMIC_FEATURES[f].format(year=year)
    return os.path.join(RASTER_DIR, f"{f}.tif")


def detect_field(gdf, normmap, name):
    best, best_ov = None, 0.0
    sample = {}
    for c in gdf.columns:
        if c == gdf.geometry.name:
            continue
        u = gdf[c].dropna().unique()
        if len(u) > 5000:
            continue
        vals = {_norm(v) for v in u}
        ov = len(vals & set(normmap)) / max(len(normmap), 1)
        sample[c] = list(u[:4])
        if ov > best_ov:
            best, best_ov = c, ov
    if best is None or best_ov < 0.5:
        raise ValueError(f"Kolom label {name} tidak terdeteksi di shapefile (kecocokan tertinggi "
                         f"{best_ov:.0%}). Isi {name}_FIELD manual. Kolom tersedia & contoh nilai: {sample}")
    log(f"  {name}: kolom shapefile '{best}' cocok {best_ov:.0%} dengan label CSV")
    return best


def rasterize_cat(f, year, M):
    """Rasterisasi shapefile LC/TANAH ke grid MASTER; kode 1..K = label CSV terurut, 0 = tak cocok."""
    import geopandas as gpd
    from rasterio import features as rfeat
    if f == "LC":
        if year not in LC_SHP:
            raise ValueError(f"LC_SHP tidak punya tahun {year}")
        shp, fld = LC_SHP[year], LC_FIELD
    else:
        shp, fld = TANAH_SHP, TANAH_FIELD
    if not os.path.exists(shp):
        raise FileNotFoundError(f"Shapefile {f} tidak ditemukan: {shp}")
    labels = CAT_LABELS[f]
    normmap = {_norm(l): i + 1 for i, l in enumerate(labels)}
    gdf = gpd.read_file(shp).to_crs(M["crs"])
    fld = fld or detect_field(gdf, normmap, f)
    codes = gdf[fld].map(lambda v: normmap.get(_norm(v), 0)).astype(int).to_numpy()
    un = gdf.loc[codes == 0, fld].astype(str).value_counts().head(8)
    log(f"  {f} {year if f == 'LC' else ''}: {int((codes > 0).sum())}/{len(codes)} poligon cocok label CSV; "
        f"tak cocok -> FR netral" + (f" (contoh: {dict(un)})" if len(un) else ""))
    shapes = ((g, int(c)) for g, c in zip(gdf.geometry, codes) if c > 0 and g is not None and not g.is_empty)
    arr = rfeat.rasterize(shapes, out_shape=M["shape"], transform=M["transform"], fill=0, dtype="int16")
    CAT_CODES[f] = {i + 1: l for i, l in enumerate(labels)}
    return arr.astype(np.float32)


# =====================================================================
# 3. DATA & BLOK
# =====================================================================
def merge_small_blocks(df, min_pts):
    df = df.copy()
    while True:
        cnt = df["BLOCK"].value_counts()
        small = cnt[cnt < min_pts]
        if small.empty or len(cnt) <= 2:
            break
        b = small.sort_values().index[0]
        cent = df.groupby("BLOCK")[[X_COL, Y_COL]].mean()
        d = np.hypot(cent[X_COL] - cent.loc[b, X_COL], cent[Y_COL] - cent.loc[b, Y_COL]).drop(b)
        df.loc[df["BLOCK"] == b, "BLOCK"] = d.idxmin()
    return df


def assign_blocks(df):
    if BLOCK_METHOD == "kmeans":
        km = KMeans(n_clusters=N_BLOCKS, n_init=20, random_state=SEED).fit(df[[X_COL, Y_COL]].to_numpy())
        df["BLOCK"] = [f"B{l:02d}" for l in km.labels_]
        src = f"k-means koordinat ({N_BLOCKS} klaster)"
    elif BLOCK_METHOD == "raster" and BASIN_RASTER:
        ids = sample_raster(BASIN_RASTER, df[X_COL], df[Y_COL])
        bad = np.isnan(ids)
        if bad.any():
            tree = cKDTree(df.loc[~bad, [X_COL, Y_COL]].to_numpy())
            _, nn = tree.query(df.loc[bad, [X_COL, Y_COL]].to_numpy())
            ids[bad] = ids[~bad][nn]
            log(f"  {bad.sum()} titik di luar raster basin -> diberi id basin titik terdekat")
        df["BLOCK"] = ids.astype(int).astype(str)
        src = f"raster basin ({BASIN_RASTER})"
    elif BLOCK_COL in df.columns:
        df["BLOCK"] = df[BLOCK_COL].astype(str)
        src = f"kolom {BLOCK_COL}"
    elif FALLBACK_BLOCK_COL in df.columns:
        df["BLOCK"] = df[FALLBACK_BLOCK_COL].astype(str)
        src = f"kolom {FALLBACK_BLOCK_COL} (blok lama)"
    else:
        raise ValueError("Tidak ada sumber blok. Atur BLOCK_METHOD / BLOCK_COL / BASIN_RASTER.")
    n_before = df["BLOCK"].nunique()
    df = merge_small_blocks(df, MIN_BLOCK_POINTS)
    log(f"  Blok dari {src}: {n_before} blok -> {df['BLOCK'].nunique()} setelah penggabungan "
        f"(min {MIN_BLOCK_POINTS} titik)")
    return df


def load_data():
    df = pd.read_csv(DATA_CSV)
    base = CAT_FEATURES + CONT_FEATURES
    miss = [c for c in base + [X_COL, Y_COL, TARGET] if c not in df.columns]
    if miss:
        raise ValueError(f"Kolom tidak ada di CSV: {miss}")
    df = ensure_road_density(df)
    df["CSV_ROW"] = np.arange(len(df)) + 2          # nomor baris di file CSV (baris 1 = header) -> pelacakan titik
    need = base + [X_COL, Y_COL, TARGET] + [c for c in ROAD_DENS_COLS if c in df.columns]
    n0 = len(df)
    df = df.dropna(subset=need).reset_index(drop=True)
    log(f"Data: {n0} baris, {n0 - len(df)} dibuang (NaN) -> {len(df)} titik "
        f"({int(df[TARGET].sum())} banjir / {int((1 - df[TARGET]).sum())} non-banjir)")
    df[TARGET] = df[TARGET].astype(int)
    for c in CAT_FEATURES:
        df[c] = df[c].astype(str)
        CAT_LABELS[c] = sorted(df[c].unique())
    df = assign_blocks(df)
    if BNPB_COL in df.columns:
        df["BNPB"] = df[BNPB_COL].astype(float)
    else:
        path = prepare_bnpb() if _bnpb_sources() else None
        STATE["bnpb_tif"] = path
        if path:
            v = sample_raster(path, df[X_COL], df[Y_COL])
            df["BNPB"] = np.clip(np.where(np.isnan(v), 0.0, v), 0.0, 1.0)  # nodata BNPB = 0
            log("  BNPB di-sample dari raster (nodata -> 0)")
        else:
            df["BNPB"] = np.nan
    return df


def block_qc(df):
    g = df.groupby("BLOCK").agg(n=(TARGET, "size"), n_flood=(TARGET, "sum"),
                                x=(X_COL, "mean"), y=(Y_COL, "mean")).reset_index()
    g["pct_flood"] = (100 * g["n_flood"] / g["n"]).round(1)
    return g


def scenario_features(name):
    base = CAT_FEATURES + CONT_FEATURES
    if name == "baseline":
        return base
    if name == "no_road":
        return [f for f in base if f != ROAD_FEATURE]
    if name == "road_density":
        cols = [c for c in ROAD_DENS_COLS]
        return None if not cols else [f for f in base if f != ROAD_FEATURE] + cols
    raise ValueError(name)


# =====================================================================
# 4. FREQUENCY RATIO, SHANNON ENTROPY, MODEL
# =====================================================================
def make_bins(x, n):
    return np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))


def assign_bins(x, edges):
    if len(edges) <= 2:
        return np.zeros(len(x), dtype=int)
    return np.searchsorted(edges[1:-1], x, side="right").astype(int)


def aspect_class(a):
    a = np.asarray(a, float)
    c = (((a + 22.5) % 360) // 45).astype(int)      # 0..7 (8 arah mata angin)
    c[a < 0] = 8                                    # datar (-1)
    return c


class FRFeature:
    """Frequency ratio per kelas (dihitung dari data TRAINING saja) + divergensi entropi."""

    def __init__(self, kind):
        self.kind = kind

    def _classify(self, x):
        if self.kind == "cat":
            return pd.Series(x).astype(str).to_numpy()
        if self.kind == "aspect":
            return aspect_class(x)
        return assign_bins(np.asarray(x, float), self.edges)

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y).astype(int)
        if self.kind == "quant":
            self.edges = make_bins(x.astype(float), N_BINS)
        cls = self._classify(x)
        N, Nf = len(y), y.sum()
        g = pd.DataFrame({"c": cls, "y": y}).groupby("c")["y"].agg(["sum", "count"])
        fr = (g["sum"] / max(Nf, 1)) / (g["count"] / N)
        self.fr = {k: float(v) for k, v in fr.items()}
        k, s = len(fr), fr.sum()
        if k > 1 and s > 0:
            p = (fr / s).to_numpy()
            E = float(-(1.0 / np.log(k)) * xlogy(p, p).sum())
        else:
            E = 1.0                                   # fitur tanpa informasi
        self.E, self.D = E, 1.0 - E
        if self.kind != "cat":
            m = int(max(self.fr.keys())) + 1
            self.arr = np.ones(m)
            for kk, vv in self.fr.items():
                self.arr[int(kk)] = vv
        return self

    def transform(self, x):
        cls = self._classify(np.asarray(x))
        if self.kind == "cat":
            return pd.Series(cls).map(self.fr).fillna(1.0).to_numpy(float)   # kelas baru -> netral
        out = np.ones(len(cls))
        ok = cls < len(self.arr)
        out[ok] = self.arr[cls[ok]]
        return out


class SEModel:
    """FSI = sum_i W_i * FR_ij ; W_i dari entropi Shannon. Keluaran: probabilitas (Platt)."""

    def __init__(self, feats):
        self.feats = list(feats)

    def fit(self, df):
        y = df[TARGET].to_numpy(int)
        self.ff = {f: FRFeature(kind_of(f)).fit(df[f].to_numpy(), y) for f in self.feats}
        D = np.array([self.ff[f].D for f in self.feats])
        self.w = D / D.sum() if D.sum() > 0 else np.ones(len(D)) / len(D)
        raw = self._raw(df)
        self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), y)
        return self

    def _raw(self, df):
        return sum(w * self.ff[f].transform(df[f].to_numpy()) for w, f in zip(self.w, self.feats))

    def predict(self, df):
        return self.platt.predict_proba(self._raw(df).reshape(-1, 1))[:, 1]


class MLModel:
    """RF atau GNB; fitur kategorik di-encode FR dari data training saja."""

    def __init__(self, kind, feats, params, n_jobs=1):
        self.kind, self.feats, self.params, self.n_jobs = kind, list(feats), dict(params), n_jobs

    def _X(self, df):
        cols = []
        for f in self.feats:
            cols.append(self.enc[f].transform(df[f].to_numpy()) if f in CAT_FEATURES
                        else df[f].to_numpy(float))
        return np.column_stack(cols)

    def fit(self, df):
        y = df[TARGET].to_numpy(int)
        self.enc = {f: FRFeature("cat").fit(df[f].to_numpy(), y) for f in self.feats if f in CAT_FEATURES}
        X = self._X(df)
        if self.kind == "GNB":
            self.sc = StandardScaler().fit(X)
            self.m = GaussianNB(var_smoothing=self.params["var_smoothing"]).fit(self.sc.transform(X), y)
        else:
            self.m = RandomForestClassifier(random_state=SEED, n_jobs=self.n_jobs, **self.params).fit(X, y)
        return self

    def predict(self, df):
        X = self._X(df)
        if self.kind == "GNB":
            X = self.sc.transform(X)
        return self.m.predict_proba(X)[:, 1]


# =====================================================================
# 5. INNER CV: UKURAN KOMBINASI (3/4/5) + SELEKSI FITUR + TUNING
# =====================================================================
def apply_buffer(df, tr, te):
    if BUFFER_M <= 0:
        return tr
    xy = df[[X_COL, Y_COL]].to_numpy()
    d, _ = cKDTree(xy[te]).query(xy[tr])
    return tr[d >= BUFFER_M]


def build_inner(dtr, gtr, feats, k_inner, seed):
    """Siapkan matriks per inner fold (encoding dihitung dari training inner; buffer diterapkan)."""
    y = dtr[TARGET].to_numpy(int)
    k = min(k_inner, len(np.unique(gtr)))
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for tr, va in sg.split(np.zeros(len(y)), y, gtr):
        tr = apply_buffer(dtr, tr, va)
        ytr, yva = y[tr], y[va]
        if len(np.unique(yva)) < 2 or len(np.unique(ytr)) < 2:
            continue
        a, b = dtr.iloc[tr], dtr.iloc[va]
        F = len(feats)
        Xtr, Xva, FRva, D = (np.zeros((len(tr), F)), np.zeros((len(va), F)),
                             np.zeros((len(va), F)), np.zeros(F))
        for j, f in enumerate(feats):
            ff = FRFeature(kind_of(f)).fit(a[f].to_numpy(), ytr)
            FRva[:, j] = ff.transform(b[f].to_numpy())
            D[j] = ff.D
            if kind_of(f) == "cat":
                Xtr[:, j], Xva[:, j] = ff.transform(a[f].to_numpy()), ff.transform(b[f].to_numpy())
            else:
                Xtr[:, j], Xva[:, j] = a[f].to_numpy(float), b[f].to_numpy(float)
        folds.append(dict(ytr=ytr, yva=yva, Xtr=Xtr, Xva=Xva, FRva=FRva, D=D))
    if not folds:
        raise RuntimeError("Inner CV tidak punya fold valid (cek jumlah blok / kelas).")
    return folds


def _auc_se(cols, folds, _):
    out = []
    for fd in folds:
        D = fd["D"][cols]
        w = D / D.sum() if D.sum() > 0 else np.ones(len(cols)) / len(cols)
        out.append(roc_auc_score(fd["yva"], fd["FRva"][:, cols] @ w))
    return float(np.mean(out))


def _auc_rf(cols, folds, params):
    out = []
    for fd in folds:
        m = RandomForestClassifier(random_state=SEED, n_jobs=1, **params).fit(fd["Xtr"][:, cols], fd["ytr"])
        out.append(roc_auc_score(fd["yva"], m.predict_proba(fd["Xva"][:, cols])[:, 1]))
    return float(np.mean(out))


def _auc_gnb(cols, folds, params):
    out = []
    for fd in folds:
        sc = StandardScaler().fit(fd["Xtr"][:, cols])
        m = GaussianNB(var_smoothing=params["var_smoothing"]).fit(sc.transform(fd["Xtr"][:, cols]), fd["ytr"])
        out.append(roc_auc_score(fd["yva"], m.predict_proba(sc.transform(fd["Xva"][:, cols]))[:, 1]))
    return float(np.mean(out))


_SCORERS = {"SE": _auc_se, "RF": _auc_rf, "GNB": _auc_gnb}


def exhaustive(kind, folds, n_feats, size, params, n_jobs):
    combos = [list(c) for c in itertools.combinations(range(n_feats), size)]
    fn = _SCORERS[kind]
    if kind == "RF":
        res = Parallel(n_jobs=n_jobs)(delayed(fn)(c, folds, params) for c in combos)
    else:
        res = [fn(c, folds, params) for c in combos]
    i = int(np.argmax(res))
    return combos[i], float(res[i])


def pick_size(kind, folds, n_feats, params):
    """Cari kombinasi terbaik per ukuran; naik ukuran hanya jika dAUC >= PARSIMONY_DELTA."""
    trace = []
    for size in COMBO_SIZES:
        if size > n_feats:
            continue
        cols, auc = exhaustive(kind, folds, n_feats, size, params, N_JOBS if kind == "RF" else 1)
        trace.append((size, cols, auc))
    cur = trace[0]
    for nxt in trace[1:]:
        if nxt[2] - cur[2] >= PARSIMONY_DELTA:
            cur = nxt
        else:
            break
    return cur[1], cur[2], cur[0], {s: a for s, _, a in trace}


def tune(kind, folds, cols, grid):
    configs = list(ParameterGrid(grid))
    fn = _SCORERS[kind]
    if kind == "RF":
        res = Parallel(n_jobs=N_JOBS)(delayed(fn)(cols, folds, c) for c in configs)
    else:
        res = [fn(cols, folds, c) for c in configs]
    i = int(np.argmax(res))
    return configs[i], float(res[i])


def select_and_tune(dtr, gtr, feats, seed):
    folds = build_inner(dtr, gtr, feats, K_INNER, seed)
    base = {"SE": None, "RF": RF_SEARCH_PARAMS, "GNB": dict(var_smoothing=1e-9)}
    out = {}
    for kind in ["SE", "RF", "GNB"]:
        cols, auc, size, by_size = pick_size(kind, folds, len(feats), base[kind])
        if kind == "SE":
            params, auc_final = {}, auc
        else:
            params, auc_final = tune(kind, folds, cols, RF_GRID if kind == "RF" else GNB_GRID)
        out[kind] = dict(feats=[feats[i] for i in cols], sel_auc=auc_final, params=params,
                         size=size, sizes_auc=by_size)
    return out


def fit_models(dtr, sel, n_jobs=1):
    return {"SE": SEModel(sel["SE"]["feats"]).fit(dtr),
            "RF": MLModel("RF", sel["RF"]["feats"], sel["RF"]["params"], n_jobs).fit(dtr),
            "GNB": MLModel("GNB", sel["GNB"]["feats"], sel["GNB"]["params"]).fit(dtr)}


# =====================================================================
# 6. NESTED SPATIAL CV (dengan checkpoint)
# =====================================================================
def outer_splits(df):
    g, y = df["BLOCK"].to_numpy(), df[TARGET].to_numpy()
    ng = len(np.unique(g))
    out = []
    if ng <= LOGO_MAX_BLOCKS:
        for fo, (tr, te) in enumerate(LeaveOneGroupOut().split(y, y, g)):
            out.append((0, fo, tr, te))
    else:
        for r in range(N_REPEATS):
            sg = StratifiedGroupKFold(n_splits=min(K_OUTER, ng), shuffle=True, random_state=SEED + r)
            for fo, (tr, te) in enumerate(sg.split(np.zeros(len(y)), y, g)):
                out.append((r, fo, tr, te))
    return out


def signature(df, feats):
    """Sidik jari data + blok + pengaturan; checkpoint/model hanya dipakai jika sama persis."""
    cols = [X_COL, Y_COL, TARGET, "BLOCK"] + list(feats)
    h = hashlib.md5(pd.util.hash_pandas_object(df[cols].astype(str), index=False).values.tobytes()).hexdigest()
    cfg = dict(v=2, data=h, feats=list(feats), seed=SEED, k_outer=K_OUTER, k_inner=K_INNER,
               buffer=BUFFER_M, bins=N_BINS, sizes=list(COMBO_SIZES), delta=PARSIMONY_DELTA,
               rf_search=RF_SEARCH_PARAMS, rf_grid=RF_GRID,
               gnb_grid=[float(v) for v in GNB_GRID["var_smoothing"]],
               perm_imp=N_PERM_IMP, logo=LOGO_MAX_BLOCKS)
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def _outer_iteration(df, feats, groups, rep, fo, tr, te):
    n_tr0 = len(tr)
    tr = apply_buffer(df, tr, te)
    dtr, dte = df.iloc[tr], df.iloc[te]
    sel = select_and_tune(dtr, groups[tr], feats, seed=SEED + 1000 * rep + fo)
    models = fit_models(dtr, sel)
    yte = dte[TARGET].to_numpy(int)
    rng = np.random.default_rng(SEED + 7919 * rep + fo)
    row = pd.DataFrame({"idx": te, "repeat": rep, "outer": fo})
    fold_rows, sel_rows, imp_rows, aucs = [], [], [], {}
    for m, mod in models.items():
        p = mod.predict(dte)
        row[m] = p
        ok = len(np.unique(yte)) > 1
        auc = roc_auc_score(yte, p) if ok else np.nan
        aucs[m] = auc
        fold_rows.append(dict(repeat=rep, outer=fo, model=m, n_test=len(te), n_flood=int(yte.sum()),
                              n_train=len(tr), n_train_dropped_buffer=n_tr0 - len(tr),
                              selection_cv_auc=sel[m]["sel_auc"], test_auc=auc,
                              optimism=sel[m]["sel_auc"] - auc if ok else np.nan))
        sel_rows.append(dict(repeat=rep, outer=fo, model=m, n_features=sel[m]["size"],
                             features=";".join(sel[m]["feats"]),
                             auc_by_size=json.dumps({str(k): round(v, 4) for k, v in sel[m]["sizes_auc"].items()}),
                             params=json.dumps(sel[m]["params"], default=float)))
        if ok:
            for f in sel[m]["feats"]:
                drops = []
                for _ in range(N_PERM_IMP):
                    d2 = dte.copy()
                    d2[f] = rng.permutation(d2[f].to_numpy())
                    drops.append(auc - roc_auc_score(yte, mod.predict(d2)))
                imp_rows.append(dict(repeat=rep, outer=fo, model=m, feature=f, auc_drop=float(np.mean(drops))))
    return dict(row=row, fold_rows=fold_rows, sel_rows=sel_rows, imp_rows=imp_rows, aucs=aucs, n_te=len(te))


def run_nested(df, feats, tag):
    log(f"[{tag}] nested spatial CV | {len(feats)} fitur | ukuran kombinasi {list(COMBO_SIZES)} (parsimoni)")
    splits = outer_splits(df)
    groups = df["BLOCK"].to_numpy()
    sig = signature(df, feats)
    ck_dir = os.path.join(OUT_DIR, "checkpoints", tag)
    os.makedirs(ck_dir, exist_ok=True)
    parts = []
    for it, (rep, fo, tr, te) in enumerate(splits):
        path = os.path.join(ck_dir, f"r{rep}_f{fo}.pkl")
        res, src = None, "dihitung"
        if os.path.exists(path):
            try:
                ck = joblib.load(path)
                if ck.get("sig") == sig:
                    res, src = ck["res"], "checkpoint"
            except Exception:
                res = None
        t0 = time.time()
        if res is None:
            res = _outer_iteration(df, feats, groups, rep, fo, tr, te)
            joblib.dump(dict(sig=sig, res=res), path)
        log(f"  [{tag}] iterasi {it + 1}/{len(splits)} (repeat {rep}, fold {fo}) {src} {time.time() - t0:.0f}s | "
            f"test n={res['n_te']} | " + " ".join(f"{m}={a:.3f}" for m, a in res["aucs"].items()))
        parts.append(res)
    oof = pd.concat([p["row"] for p in parts], ignore_index=True)
    fold_df = pd.DataFrame([r for p in parts for r in p["fold_rows"]])
    sel_df = pd.DataFrame([r for p in parts for r in p["sel_rows"]])
    imp_df = pd.DataFrame([r for p in parts for r in p["imp_rows"]])
    return oof, fold_df, sel_df, imp_df


# =====================================================================
# 7. METRIK, CI, UJI MODEL
# =====================================================================
def ece_score(y, p, n_bins=8):
    q = pd.qcut(p, q=n_bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b", observed=True).agg(
        n=("y", "size"), mean_p=("p", "mean"), obs=("y", "mean"))
    return float((g["n"] * (g["obs"] - g["mean_p"]).abs()).sum() / g["n"].sum()), g.reset_index(drop=True)


def calib_slope_intercept(y, p):
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_indices(blocks, n_boot, seed):
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(blocks, return_inverse=True)
    by = [np.where(inv == i)[0] for i in range(len(ub))]
    use_block = len(ub) >= 10
    n = len(blocks)
    out = []
    for _ in range(n_boot):
        if use_block:
            sel = rng.integers(0, len(ub), len(ub))
            out.append(np.concatenate([by[i] for i in sel]))
        else:
            out.append(rng.integers(0, n, n))
    return out, use_block


_METRICS = {"AUC": roc_auc_score, "PR_AUC": average_precision_score, "Brier": brier_score_loss}


def pooled_metrics_ci(y, scores, blocks):
    idxs, use_block = bootstrap_indices(blocks, N_BOOT, SEED)
    rows, boot_store = [], {m: {k: [] for k in _METRICS} for m in scores}
    for idx in idxs:
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for m, s in scores.items():
            for k, fn in _METRICS.items():
                if k == "Brier" and m == "BNPB":
                    continue
                boot_store[m][k].append(fn(yy, s[idx]))
    for m, s in scores.items():
        for k, fn in _METRICS.items():
            if k == "Brier" and m == "BNPB":
                continue
            v = fn(y, s)
            b = np.array(boot_store[m][k])
            rows.append(dict(model=m, metric=k, estimate=v, ci_low=np.percentile(b, 2.5),
                             ci_high=np.percentile(b, 97.5), boot_n=len(b)))
    res = pd.DataFrame(rows)
    res["ci_method"] = "blok" if use_block else "titik (blok < 10; CI cenderung terlalu sempit)"
    return res, idxs


def pairwise_tests(y, scores, idxs):
    rows = []
    for a, b in itertools.combinations(list(scores), 2):
        d_obs = roc_auc_score(y, scores[a]) - roc_auc_score(y, scores[b])
        d = []
        for idx in idxs:
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            d.append(roc_auc_score(yy, scores[a][idx]) - roc_auc_score(yy, scores[b][idx]))
        d = np.array(d)
        p_boot = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        z, p_dl = delong_test(y, scores[a], scores[b])
        rows.append(dict(comparison=f"{a} - {b}", delta_auc=d_obs, ci_low=np.percentile(d, 2.5),
                         ci_high=np.percentile(d, 97.5), p_boot=p_boot, p_delong=p_dl))
    return pd.DataFrame(rows)


def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong_test(y, s1, s2):
    """DeLong untuk 2 AUC berkorelasi (mengabaikan klasterisasi spasial -> cenderung anti-konservatif)."""
    order = np.argsort(-y, kind="stable")
    yy = y[order]
    m = int(yy.sum())
    n = len(yy) - m
    preds = np.vstack([s1[order], s2[order]])
    k = preds.shape[0]
    tx, ty, tz = np.empty([k, m]), np.empty([k, n]), np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return np.nan, np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(z), float(2 * (1 - norm.cdf(abs(z))))


def threshold_table(y, scores):
    rows = []
    for m, s in scores.items():
        ths = THRESHOLDS if m != "BNPB" else [1e-9] + THRESHOLDS     # BNPB: ">0" = ada bahaya sama sekali
        for t in ths:
            pred = (s >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            rows.append(dict(model=m, threshold=("BNPB>0" if (m == "BNPB" and t == 1e-9) else t),
                             TN=tn, FP=fp, FN=fn, TP=tp,
                             accuracy=(tp + tn) / len(y),
                             precision=tp / (tp + fp) if tp + fp else np.nan,
                             recall=tp / (tp + fn) if tp + fn else np.nan,
                             specificity=tn / (tn + fp) if tn + fp else np.nan,
                             F1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan))
    return pd.DataFrame(rows)


# =====================================================================
# 8. DIAGNOSTIK SPASIAL (Moran's I)
# =====================================================================
def dist_matrix(xy):
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))


def knn_weights(D, k):
    n = len(D)
    W = np.zeros((n, n))
    idx = np.argsort(D, axis=1)[:, 1:k + 1]
    for i in range(n):
        W[i, idx[i]] = 1.0 / k
    return W


def moran_I(z, W):
    z = z - z.mean()
    den = (z @ z)
    return float((len(z) / W.sum()) * (z @ W @ z) / den) if den > 0 else np.nan


def moran_test(z, W, n_perm, rng):
    I = moran_I(z, W)
    perm = np.array([moran_I(rng.permutation(z), W) for _ in range(n_perm)])
    return I, float((1 + (perm >= I).sum()) / (n_perm + 1)), float((I - perm.mean()) / perm.std())


def correlogram(z, D, edges, n_perm, rng):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        W = ((D > lo) & (D <= hi)).astype(float)
        if W.sum() < 20:
            continue
        I, p, zs = moran_test(z, W, n_perm, rng)
        rows.append(dict(lag_from=lo, lag_to=hi, n_pairs=int(W.sum()), moran_I=I, p_value=p))
    return pd.DataFrame(rows)


# =====================================================================
# 9. UJI ASUMSI GNB
# =====================================================================
def _kde(ax, v, color):
    if len(v) > 2 and np.ptp(v) > 0:
        xs = np.linspace(v.min(), v.max(), 200)
        try:
            ax.plot(xs, gaussian_kde(v)(xs), color=color, lw=1.4)
        except Exception:
            pass


def gnb_assumptions(df, outdir):
    """Normalitas per kelas, korelasi Spearman, VIF. Fitur = input GNB (LC/TANAH sebagai FR;
    deskriptif, dihitung dari seluruh data)."""
    os.makedirs(outdir, exist_ok=True)
    y = df[TARGET].to_numpy(int)
    cols = {}
    for f in CAT_FEATURES + CONT_FEATURES:
        if f in CAT_FEATURES:
            cols["FR_" + f] = FRFeature("cat").fit(df[f].to_numpy(), y).transform(df[f].to_numpy())
        else:
            cols[f] = df[f].to_numpy(float)
    Xd = pd.DataFrame(cols)
    names = list(Xd.columns)
    classes = [(0, "non-banjir", "#4c78a8"), (1, "banjir", "#d62728")]

    rows = []
    for f in names:
        for c, lab, _ in classes:
            v = Xd.loc[y == c, f].to_numpy()
            if np.ptp(v) > 0:
                W, p = shapiro(v)
            else:
                W, p = np.nan, np.nan
            rows.append(dict(feature=f, kelas=lab, n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                             skewness=skew(v), excess_kurtosis=kurtosis(v), shapiro_W=W, shapiro_p=p,
                             normal_alpha_0_05=(bool(p > 0.05) if np.isfinite(p) else False)))
    tbl_norm = pd.DataFrame(rows)

    nr, nc = int(np.ceil(len(names) / 3)), 3
    fig, axs = plt.subplots(nr, nc, figsize=(13, 3.2 * nr))
    for ax, f in zip(axs.ravel(), names):
        for c, lab, col in classes:
            v = Xd.loc[y == c, f].to_numpy()
            ax.hist(v, bins=20, density=True, alpha=0.35, color=col, label=lab)
            _kde(ax, v, col)
        ax.set_title(f, fontsize=9)
        ax.legend(fontsize=7)
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    save_fig(fig, os.path.join(outdir, "assumption_hist_kde.png"))

    fig, axs = plt.subplots(nr, nc, figsize=(13, 3.2 * nr))
    for ax, f in zip(axs.ravel(), names):
        for c, lab, col in classes:
            v = Xd.loc[y == c, f].to_numpy()
            if np.ptp(v) > 0:
                (osm, osr), _ = probplot(v, dist="norm")
                ax.scatter(osm, (osr - osr.mean()) / osr.std(), s=6, color=col, alpha=0.6, label=lab)
        ax.plot([-3, 3], [-3, 3], "k--", lw=0.8)
        ax.set_title(f, fontsize=9)
        ax.legend(fontsize=7)
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    save_fig(fig, os.path.join(outdir, "assumption_qq.png"))

    rho = Xd.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(rho.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{rho.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Korelasi Spearman antar fitur (input GNB)")
    save_fig(fig, os.path.join(outdir, "assumption_spearman.png"))
    hi = [dict(feature_1=a, feature_2=b, spearman_rho=rho.loc[a, b])
          for a, b in itertools.combinations(names, 2) if abs(rho.loc[a, b]) >= ASSUMPTION_RHO]
    tbl_hi = pd.DataFrame(hi, columns=["feature_1", "feature_2", "spearman_rho"])
    if len(tbl_hi):
        tbl_hi = tbl_hi.reindex(tbl_hi["spearman_rho"].abs().sort_values(ascending=False).index)

    Z = ((Xd - Xd.mean()) / Xd.std(ddof=0)).to_numpy()
    vif = []
    for j, f in enumerate(names):
        A = np.column_stack([np.ones(len(Z)), np.delete(Z, j, axis=1)])
        beta, *_ = np.linalg.lstsq(A, Z[:, j], rcond=None)
        ss_res = float(((Z[:, j] - A @ beta) ** 2).sum())
        ss_tot = float(((Z[:, j] - Z[:, j].mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        vif.append(dict(feature=f, VIF=(1 / (1 - r2) if r2 < 1 else np.inf)))
    tbl_vif = pd.DataFrame(vif).sort_values("VIF", ascending=False)
    tbl_vif["flag"] = np.where(tbl_vif["VIF"] > 10, ">10", np.where(tbl_vif["VIF"] > 5, ">5", "ok"))
    log(f"Uji asumsi GNB: {int((~tbl_norm['normal_alpha_0_05']).sum())}/{len(tbl_norm)} kombinasi fitur-kelas "
        f"menolak normalitas; {len(tbl_hi)} pasangan |rho|>={ASSUMPTION_RHO}; VIF maks {tbl_vif['VIF'].max():.1f}")
    return {"assumption_normality": tbl_norm, "assumption_spearman": rho.reset_index().rename(columns={"index": "feature"}),
            "assumption_high_corr": tbl_hi, "assumption_VIF": tbl_vif}


# =====================================================================
# 10. LAPORAN PER SKENARIO
# =====================================================================
def scenario_report(df, oof, fold_df, sel_df, imp_df, tag, outdir, full=True):
    os.makedirs(outdir, exist_ok=True)
    tables = {}
    om = oof.groupby("idx")[["SE", "RF", "GNB"]].mean()
    d = df.loc[om.index].copy()
    for m in ["SE", "RF", "GNB"]:
        d[m] = om[m].to_numpy()
    y = d[TARGET].to_numpy(int)
    blocks = d["BLOCK"].to_numpy()
    scores = {m: d[m].to_numpy() for m in ["SE", "RF", "GNB"]}
    if d["BNPB"].notna().all():
        scores["BNPB"] = d["BNPB"].to_numpy(float)

    ci, idxs = pooled_metrics_ci(y, scores, blocks)
    tables["summary_CI"] = ci
    tables["fold_variability"] = fold_df.groupby("model").agg(
        auc_mean=("test_auc", "mean"), auc_sd=("test_auc", "std"), auc_min=("test_auc", "min"),
        auc_max=("test_auc", "max"), selection_cv_auc=("selection_cv_auc", "mean"),
        optimism=("optimism", "mean"), n_outer=("test_auc", "count")).reset_index()
    tables["fold_metrics"] = fold_df
    if oof["repeat"].nunique() > 1:
        rr = []
        for r, g in oof.groupby("repeat"):
            yy = df.loc[g["idx"], TARGET].to_numpy(int)
            for m in ["SE", "RF", "GNB"]:
                rr.append(dict(repeat=r, model=m, pooled_auc=roc_auc_score(yy, g[m].to_numpy())))
        tables["repeat_auc"] = pd.DataFrame(rr)

    if ROAD_FEATURE in d.columns:
        d0 = COMMON_SUPPORT_MIN_DIST
        if d0 is None:
            d0 = float(d.loc[d[TARGET] == 0, ROAD_FEATURE].min())
        sub = (d[ROAD_FEATURE] >= d0).to_numpy()
        if sub.sum() > 20 and len(np.unique(y[sub])) > 1:
            ci_s, _ = pooled_metrics_ci(y[sub], {m: s[sub] for m, s in scores.items()}, blocks[sub])
            ci_s["subset"] = f"{ROAD_FEATURE} >= {d0:.1f} m (n={int(sub.sum())}, banjir={int(y[sub].sum())})"
            tables["common_support_CI"] = ci_s
    if not full:
        d.to_csv(os.path.join(outdir, "OOF_PREDICTIONS.csv"), index=False)
        return tables, d

    tables["pairwise_AUC"] = pairwise_tests(y, scores, idxs)
    tables["threshold_sensitivity"] = threshold_table(y, scores)

    cal_rows, cal_bins = [], []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    for m in ["SE", "RF", "GNB"]:
        e, g = ece_score(y, scores[m])
        sl, ic = calib_slope_intercept(y, scores[m])
        cal_rows.append(dict(model=m, brier=brier_score_loss(y, scores[m]), ECE=e,
                             calibration_slope=sl, calibration_intercept=ic))
        g["model"] = m
        cal_bins.append(g)
        ax[0].plot(g["mean_p"], g["obs"], "o-", label=f"{m} (ECE={e:.3f})")
        ax[1].hist(scores[m], bins=20, alpha=0.45, label=m)
    ax[0].set_xlabel("Probabilitas prediksi (rata-rata bin kuantil)")
    ax[0].set_ylabel("Proporsi banjir teramati")
    ax[0].set_title("Reliability diagram (OOF, nested spatial CV)")
    ax[0].legend()
    ax[1].set_xlabel("Probabilitas prediksi")
    ax[1].set_title("Distribusi probabilitas")
    ax[1].legend()
    save_fig(fig, os.path.join(outdir, "calibration.png"))
    tables["calibration"] = pd.DataFrame(cal_rows)
    tables["calibration_bins"] = pd.concat(cal_bins, ignore_index=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for m, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y, s):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        ax[1].plot(rc, pr, label=f"{m} (AP={average_precision_score(y, s):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("FPR")
    ax[0].set_ylabel("TPR")
    ax[0].legend()
    ax[0].set_title("ROC (OOF)")
    ax[1].axhline(y.mean(), color="k", ls="--", lw=1)
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].legend()
    ax[1].set_title("Precision-Recall (OOF)")
    save_fig(fig, os.path.join(outdir, "roc_pr.png"))

    rng = np.random.default_rng(SEED)
    xy = d[[X_COL, Y_COL]].to_numpy()
    D = dist_matrix(xy)
    W = knn_weights(D, MORAN_K)
    mrows = []
    I, p, zs = moran_test(y.astype(float), W, N_PERM_MORAN, rng)
    mrows.append(dict(variable="label Banjir (0/1)", moran_I=I, p_value=p, z=zs))
    for m in ["SE", "RF", "GNB"]:
        I, p, zs = moran_test(y - scores[m], W, N_PERM_MORAN, rng)
        mrows.append(dict(variable=f"residual {m} (y - p)", moran_I=I, p_value=p, z=zs))
    tables["moran_residual"] = pd.DataFrame(mrows)
    cg = []
    for name, z in [("label", y.astype(float)), ("residual RF", y - scores["RF"]),
                    ("residual SE", y - scores["SE"]), ("residual GNB", y - scores["GNB"])]:
        c = correlogram(z, D, CORRELOGRAM_EDGES, 199, rng)
        c["variable"] = name
        cg.append(c)
    cgd = pd.concat(cg, ignore_index=True)
    tables["moran_correlogram"] = cgd
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, g in cgd.groupby("variable"):
        ax.plot((g["lag_from"] + g["lag_to"]) / 2, g["moran_I"], "o-", label=name)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("Jarak antar titik (m, tengah kelas jarak)")
    ax.set_ylabel("Moran's I")
    ax.set_title("Correlogram: dasar ukuran blok & buffer")
    ax.legend()
    save_fig(fig, os.path.join(outdir, "moran_correlogram.png"))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for k, m in enumerate(["RF", "SE"]):
        pred = (scores[m] >= 0.5).astype(int)
        cat = np.where((y == 1) & (pred == 1), "TP", np.where((y == 0) & (pred == 0), "TN",
                       np.where((y == 0) & (pred == 1), "FP (komisi)", "FN (omisi)")))
        for c, col in [("TN", "#bdbdbd"), ("TP", "#2b8cbe"), ("FP (komisi)", "#f28e2b"), ("FN (omisi)", "#d62728")]:
            mk = cat == c
            ax[k].scatter(xy[mk, 0], xy[mk, 1], s=14 if c in ("TP", "TN") else 28, c=col, label=f"{c} ({mk.sum()})")
        ax[k].set_title(f"Omisi/komisi {m} (p >= 0.5, OOF)")
        ax[k].set_aspect("equal")
        ax[k].legend(fontsize=8)
    save_fig(fig, os.path.join(outdir, "omission_commission.png"))
    for m in ["SE", "RF", "GNB"]:
        d[f"resid_{m}"] = y - scores[m]

    if len(sel_df):
        n_it = sel_df[["repeat", "outer"]].drop_duplicates().shape[0]
        rows = []
        for m, g in sel_df.groupby("model"):
            cnt = pd.Series(";".join(g["features"]).split(";")).value_counts()
            for f, c in cnt.items():
                rows.append(dict(model=m, feature=f, selected_in=int(c), of=n_it, frequency=c / n_it))
        st = pd.DataFrame(rows)
        if len(imp_df):
            pi = imp_df.groupby(["model", "feature"])["auc_drop"].agg(["mean", "std"]).reset_index()
            pi.columns = ["model", "feature", "perm_importance_auc_drop_mean", "perm_importance_sd"]
            st = st.merge(pi, on=["model", "feature"], how="left")
        tables["feature_stability"] = st.sort_values(["model", "frequency"], ascending=[True, False])
        tables["selected_per_fold"] = sel_df
        tables["feature_count_choice"] = (sel_df.groupby(["model", "n_features"]).size()
                                          .rename("n_iterations").reset_index())
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharex=False)
        for k, m in enumerate(["SE", "RF", "GNB"]):
            g = st[st["model"] == m].sort_values("frequency")
            ax[k].barh(g["feature"], g["frequency"], color="#4c78a8")
            ax[k].set_title(f"{m}: frekuensi terpilih ({n_it} iterasi)")
            ax[k].set_xlim(0, 1)
        save_fig(fig, os.path.join(outdir, "feature_stability.png"))

    d.to_csv(os.path.join(outdir, "OOF_PREDICTIONS.csv"), index=False)
    return tables, d


# =====================================================================
# 11. MODEL FINAL (seluruh data) -> .pkl + .json
# =====================================================================
def _ff_spec(ff):
    return dict(kind=ff.kind, FR={str(k): v for k, v in ff.fr.items()}, entropy=ff.E, divergence=ff.D,
                edges=(None if ff.kind != "quant" else [float(e) for e in ff.edges]))


def model_spec(m, mod):
    if m == "SE":
        return dict(model="SE", features=mod.feats, weights=dict(zip(mod.feats, map(float, mod.w))),
                    platt_coef=float(mod.platt.coef_[0, 0]), platt_intercept=float(mod.platt.intercept_[0]),
                    FR={f: _ff_spec(mod.ff[f]) for f in mod.feats})
    d = dict(model=m, features=mod.feats, params=mod.params,
             FR_encoding={f: _ff_spec(e) for f, e in mod.enc.items()})
    if m == "GNB":
        d.update(scaler_mean=list(map(float, mod.sc.mean_)), scaler_scale=list(map(float, mod.sc.scale_)))
    else:
        d["feature_importance"] = dict(zip(mod.feats, map(float, mod.m.feature_importances_)))
    return d


def fit_final(df, feats, tag):
    """Seleksi + tuning + fit pada SEMUA data. Dimuat dari disk jika sidik jari sama."""
    mdir = os.path.join(OUT_DIR, "models", tag)
    os.makedirs(mdir, exist_ok=True)
    bpath = os.path.join(mdir, "FINAL_BUNDLE.pkl")
    sig = signature(df, feats)
    if os.path.exists(bpath):
        try:
            b = joblib.load(bpath)
            if b.get("sig") == sig:
                log(f"[FINAL] model final dimuat dari {bpath}")
                return b["sel"], b["models"]
        except Exception as e:
            log(f"  [FINAL] bundle lama tidak bisa dimuat ({e}) -> dihitung ulang")
    log("[FINAL] seleksi + tuning (inner spatial CV) pada SEMUA data, lalu fit model akhir")
    sel = select_and_tune(df, df["BLOCK"].to_numpy(), feats, seed=SEED)
    models = fit_models(df, sel, n_jobs=N_JOBS)
    joblib.dump(dict(sig=sig, sel=sel, models=models, features_all=list(feats)), bpath)
    for m, mod in models.items():
        joblib.dump(mod, os.path.join(mdir, f"{m}_MODEL.pkl"))
    with open(os.path.join(mdir, "FINAL_SPEC.json"), "w", encoding="utf-8") as fh:
        json.dump({m: model_spec(m, mod) for m, mod in models.items()}, fh, indent=2, default=float)
    log(f"[FINAL] model disimpan -> {mdir}")
    return sel, models


def selection_table(sel):
    return pd.DataFrame([{"model": m, "n_features": v["size"], "features": ";".join(v["feats"]),
                          "params": json.dumps(v["params"], default=float), "inner_cv_auc": v["sel_auc"],
                          "inner_auc_by_size": json.dumps({str(k): round(a, 4) for k, a in v["sizes_auc"].items()})}
                         for m, v in sel.items()])


# =====================================================================
# 12. PETA & RINGKASAN SPASIAL (--maps)
# =====================================================================
def _load_arrays(feats, year):
    from rasterio.enums import Resampling
    M = master_info()
    bad = np.isnan(read_aligned(MASTER_GRID, M, Resampling.nearest))
    ins = das_inside(M)
    if ins is not None:
        bad |= ~ins
    arrays = {}
    for f in feats:
        if f in CAT_FEATURES:
            arrays[f] = rasterize_cat(f, year, M)
        else:
            p = feature_path(f, year)
            if not os.path.exists(p):
                raise FileNotFoundError(f"Raster fitur {f} tidak ditemukan: {p}")
            a = read_aligned(p, M, Resampling.bilinear)
            bad |= np.isnan(a)
            arrays[f] = a
    valid = ~bad
    for f in feats:
        if f in CAT_FEATURES:
            log(f"  {f}: {100 * float((arrays[f][valid] == 0).mean()):.1f}% piksel valid tanpa kelas cocok (FR netral)")
    return arrays, valid


def _predict_batches(model, feats, arrays, valid):
    idx = np.flatnonzero(valid.ravel())
    out = np.full(valid.size, np.nan, dtype=np.float32)
    for s in range(0, len(idx), MAP_BATCH):
        sl = idx[s:s + MAP_BATCH]
        cols = {}
        for f in feats:
            v = arrays[f].ravel()[sl]
            if f in CAT_FEATURES:
                v = pd.Series(v.astype(int)).map(CAT_CODES[f]).fillna("__NA__").to_numpy()
            cols[f] = v
        out[sl] = model.predict(pd.DataFrame(cols)).astype(np.float32)
    return out.reshape(valid.shape)


def run_maps(df, d_oof, sel, models, year, outdir, sig=None):
    from rasterio.enums import Resampling
    os.makedirs(outdir, exist_ok=True)
    M = master_info()
    needed = sorted({f for v in sel.values() for f in v["feats"]})
    log(f"[MAPS {year}] fitur dipakai: {needed}")
    # --- lompat prediksi raster jika model & raster masukan tidak berubah (maps_state.json) ---
    paths = [MASTER_GRID, DAS_SHP]
    for f in needed:
        paths.append(LC_SHP.get(year) if f == "LC" else TANAH_SHP if f == "TANAH" else feature_path(f, year))
    msig = _hash_obj(sig, _file_stamp(paths), year,
                     {m: [sel[m]["feats"], sel[m]["params"]] for m in sel}) if sig is not None else None
    state_path = os.path.join(outdir, "maps_state.json")
    prob_paths = {m: os.path.join(outdir, f"{m}_PROB.tif") for m in ["SE", "RF", "GNB"]}
    state = {}
    if os.path.exists(state_path):
        try:
            state = json.load(open(state_path, encoding="utf-8"))
        except Exception:
            state = {}
    reuse = (msig is not None and not FORCE["redo"] and not FORCE["redo_maps"]
             and state.get("sig") == msig and all(os.path.exists(p) for p in prob_paths.values()))
    maps = {}
    if reuse:
        log(f"[MAPS {year}] [SKIP] prediksi raster SE/RF/GNB sudah ada & masukan sama -> dimuat dari .tif")
        for m, p in prob_paths.items():
            maps[m] = read_aligned(p, M, Resampling.nearest)
        valid = ~(np.isnan(maps["SE"]) | np.isnan(maps["RF"]) | np.isnan(maps["GNB"]))
    else:
        arrays, valid = _load_arrays(needed, year)
        for m in ["SE", "RF", "GNB"]:
            log(f"[MAPS {year}] prediksi raster {m} ({int(valid.sum()):,} piksel)")
            maps[m] = _predict_batches(models[m], sel[m]["feats"], arrays, valid)
            write_tif(prob_paths[m], maps[m], M)
        if msig is not None:
            json.dump({"sig": msig, "year": year, "features": {m: sel[m]["feats"] for m in sel}},
                      open(state_path, "w", encoding="utf-8"), indent=2)
    pix_ha = abs(M["transform"].a * M["transform"].e) / 10000.0

    bpath = STATE.get("bnpb_tif") or (prepare_bnpb() if _bnpb_sources() else None)
    if bpath:
        bn = np.nan_to_num(read_aligned(bpath, M, Resampling.bilinear), nan=0.0)
        maps["BNPB"] = np.where(valid, np.clip(bn, 0.0, 1.0), np.nan).astype(np.float32)

    labels = ["Sangat rendah", "Rendah", "Sedang", "Tinggi", "Sangat tinggi"]
    area_rows, flood_rows = [], []
    v = valid.ravel()
    tot = int(valid.sum())
    yy = d_oof[TARGET].to_numpy()
    for m, arr in maps.items():
        cls = np.digitize(arr, CLASS_BREAKS).ravel()
        pts = d_oof[m].to_numpy(float)
        pc = np.digitize(pts, CLASS_BREAKS)
        for c in range(5):
            n_pix = int(((cls == c) & v).sum())
            n_fl = int(((pc == c) & (yy == 1)).sum())
            area_rows.append(dict(model=m, kelas=labels[c], area_ha=n_pix * pix_ha, pct_area=100 * n_pix / tot))
            flood_rows.append(dict(model=m, kelas=labels[c], n_titik=int((pc == c).sum()), n_banjir=n_fl,
                                   pct_titik_banjir=100 * n_fl / max(yy.sum(), 1), pct_area=100 * n_pix / tot,
                                   rasio_banjir_per_area=(n_fl / max(yy.sum(), 1)) / (n_pix / tot) if n_pix else np.nan))
    pd.DataFrame(area_rows).to_csv(os.path.join(outdir, "area_per_kelas.csv"), index=False)
    pd.DataFrame(flood_rows).to_csv(os.path.join(outdir, "banjir_per_kelas_OOF.csv"), index=False)

    stack = np.stack([maps["SE"], maps["RF"], maps["GNB"]])
    ens, sd = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)
    agree = np.where(valid, (stack >= HIGH_THRESHOLD).sum(axis=0), 255).astype(np.uint8)
    write_tif(os.path.join(outdir, "ENSEMBLE_MEAN.tif"), ens, M)
    write_tif(os.path.join(outdir, "UNCERTAINTY_SD_ANTAR_MODEL.tif"), sd, M)
    write_tif(os.path.join(outdir, "AGREEMENT_HIGH_COUNT.tif"), agree, M, dtype="uint8", nodata=255)
    ag = pd.Series(agree[valid]).value_counts().sort_index()
    pd.DataFrame({"jumlah_model_menilai_tinggi": ag.index, "area_ha": ag.values * pix_ha,
                  "pct_area": 100 * ag.values / ag.sum()}).to_csv(os.path.join(outdir, "agreement_area.csv"), index=False)

    if ZONE_RASTER and os.path.exists(ZONE_RASTER):
        z = read_aligned(ZONE_RASTER, M, Resampling.nearest)
        ok = valid & ~np.isnan(z)
        ids, inv = np.unique(z[ok], return_inverse=True)
        cnt = np.bincount(inv)
        rows = pd.DataFrame({"zona_id": ids, "area_ha": cnt * pix_ha})
        rows["mean_ensemble"] = np.bincount(inv, weights=ens[ok]) / cnt
        rows["mean_sd_antar_model"] = np.bincount(inv, weights=sd[ok]) / cnt
        for m in ["SE", "RF", "GNB"]:
            rows[f"pct_area_tinggi_{m}"] = 100 * np.bincount(inv, weights=(maps[m][ok] >= HIGH_THRESHOLD)) / cnt
        rows["pct_area_tinggi_ensemble"] = 100 * np.bincount(inv, weights=(ens[ok] >= HIGH_THRESHOLD)) / cnt
        if ZONE_NAMES_CSV and os.path.exists(ZONE_NAMES_CSV):
            nm = pd.read_csv(ZONE_NAMES_CSV)
            rows = rows.merge(nm, left_on="zona_id", right_on=nm.columns[0], how="left")
        rows.sort_values("pct_area_tinggi_ensemble", ascending=False).to_csv(
            os.path.join(outdir, "zona_prioritas.csv"), index=False)
    log(f"[MAPS {year}] selesai -> {outdir}")


# =====================================================================
# 12b. CACHE TAHAPAN ("kalau sudah ada -> lompat") + ANALISIS TAMBAHAN
# =====================================================================
def _hash_obj(*objs):
    """Sidik jari (md5) dari DataFrame / array / objek JSON-able. Dipakai untuk memutuskan lompat atau hitung ulang."""
    h = hashlib.md5()
    for o in objs:
        if isinstance(o, pd.Series):
            o = o.to_frame()
        if isinstance(o, pd.DataFrame):
            h.update(pd.util.hash_pandas_object(o.astype(str), index=False).values.tobytes())
            h.update(("|".join(map(str, o.columns))).encode())
        elif isinstance(o, np.ndarray):
            h.update(np.ascontiguousarray(o).tobytes())
        else:
            h.update(json.dumps(o, sort_keys=True, default=str).encode())
    return h.hexdigest()


def stage(name, sig, fn, files=()):
    """Jalankan fn() HANYA jika belum ada hasil tersimpan dengan sidik jari (sig) yang sama
    dan semua file keluaran (files) masih ada. Selain itu hitung, lalu simpan ke OUT_DIR/stage_cache/.
    --redo  -> abaikan cache tahapan (checkpoint nested CV & model final tetap dipakai)."""
    cdir = os.path.join(OUT_DIR, "stage_cache")
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".pkl")
    if not FORCE["redo"] and os.path.exists(path):
        try:
            ck = joblib.load(path)
            if ck.get("sig") == sig and all(os.path.exists(f) for f in files):
                log(f"[SKIP] {name}: hasil sebelumnya dipakai (data & pengaturan sama)")
                return ck["res"]
            log(f"[....] {name}: cache ada tapi data/pengaturan/file keluaran berubah -> hitung ulang")
        except Exception:
            log(f"[....] {name}: cache tidak bisa dibaca -> hitung ulang")
    t0 = time.time()
    log(f"[RUN ] {name}")
    res = fn()
    joblib.dump(dict(sig=sig, res=res), path)
    log(f"[DONE] {name} ({time.time() - t0:.0f}s)")
    return res


def _file_stamp(paths):
    out = []
    for p in paths:
        if p and os.path.exists(p):
            s = os.stat(p)
            out.append([os.path.basename(p), int(s.st_size), int(s.st_mtime)])
        else:
            out.append([str(p), None, None])
    return out


def oof_to_d(df, oof):
    """Rata-rata prediksi OOF antar-repeat -> satu baris per titik (sama dengan yang dipakai scenario_report)."""
    om = oof.groupby("idx")[["SE", "RF", "GNB"]].mean()
    d = df.loc[om.index].copy()
    for m in ["SE", "RF", "GNB"]:
        d[m] = om[m].to_numpy()
    return d


MODELS3 = ["SE", "RF", "GNB"]


# ---------- tabel deskriptif murah (dari seluruh data; BUKAN bagian CV) ----------
def duplicate_check(df):
    """Pasangan titik yang sangat berdekatan / kembar (cek lokasi berulang & kebocoran antar-blok)."""
    xy = df[[X_COL, Y_COL]].to_numpy(float)
    y = df[TARGET].to_numpy(int)
    blk = df["BLOCK"].to_numpy()
    tree = cKDTree(xy)
    rows = []
    for r in DUP_RADII:
        pairs = np.array(sorted(tree.query_pairs(float(r))), dtype=int).reshape(-1, 2)
        ya, yb = y[pairs[:, 0]], y[pairs[:, 1]]
        groups = {"flood-flood": (ya == 1) & (yb == 1),
                  "flood-nonflood": ((ya == 1) & (yb == 0)) | ((ya == 0) & (yb == 1)),
                  "nonflood-nonflood": (ya == 0) & (yb == 0)}
        for g, mk in groups.items():
            pp = pairs[mk]
            rows.append(dict(radius_m=r, pair_type=g, n_pairs=int(len(pp)),
                             n_points_involved=int(np.unique(pp).size),
                             n_pairs_in_different_blocks=int((blk[pp[:, 0]] != blk[pp[:, 1]]).sum())))
    return pd.DataFrame(rows)


def fr_class_report(df):
    """FR per kelas dari SELURUH data (deskriptif): jumlah titik, banjir, FR, kelas langka/kosong,
    dan berapa kelas kuantil yang benar-benar terbentuk (ties)."""
    y = df[TARGET].to_numpy(int)
    rows, summ = [], []
    for f in CAT_FEATURES + CONT_FEATURES:
        kind = kind_of(f)
        ff = FRFeature(kind).fit(df[f].to_numpy(), y)
        cls = ff._classify(df[f].to_numpy())
        t = pd.DataFrame({"c": cls, "y": y}).groupby("c")["y"].agg(["count", "sum"])
        n_rare = n_zero = 0
        for c, r in t.iterrows():
            lo = hi = np.nan
            if kind == "quant":
                e = ff.edges
                if len(e) >= 2:
                    lo, hi = float(e[int(c)]), float(e[min(int(c) + 1, len(e) - 1)])
                else:
                    lo = hi = float(e[0])
            n, n1 = int(r["count"]), int(r["sum"])
            rare, zero = n < 5, n1 == 0
            n_rare += int(rare)
            n_zero += int(zero)
            rows.append(dict(feature=f, kind=kind, class_id=str(c), bin_low=lo, bin_high=hi, n=n,
                             n_flood=n1, n_nonflood=n - n1, FR=float(ff.fr[c]),
                             rare_lt5_points=rare, zero_flood=zero))
        formed = max(len(ff.edges) - 1, 1) if kind == "quant" else len(t)
        summ.append(dict(feature=f, kind=kind, bins_requested=(N_BINS if kind == "quant" else np.nan),
                         classes_formed=formed, classes_rare_lt5_points=n_rare, classes_zero_flood=n_zero,
                         entropy_E=ff.E, divergence_D=ff.D))
    summ = pd.DataFrame(summ)
    D = summ["divergence_D"].to_numpy()
    summ["SE_weight_if_all_factors"] = D / D.sum() if D.sum() > 0 else np.nan
    return pd.DataFrame(rows), summ


def descriptive_by_class(df):
    rows = []
    cols = CONT_FEATURES + [c for c in ROAD_DENS_COLS if c in df.columns]
    for f in cols:
        for c, lab in [(0, "non-banjir"), (1, "banjir")]:
            v = df.loc[df[TARGET] == c, f].astype(float)
            rows.append(dict(feature=f, kelas=lab, n=int(len(v)), mean=v.mean(), sd=v.std(), median=v.median(),
                             min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


def descriptive_tables(df):
    rep, summ = fr_class_report(df)
    return {"duplicate_check": duplicate_check(df), "fr_class_report": rep, "fr_feature_summary": summ,
            "descriptive_by_class": descriptive_by_class(df)}


def pipeline_notes_table():
    """Ringkasan 'apa yang SEBENARNYA dilakukan script' -> rujukan untuk menulis Methods agar sama dengan kode."""
    n = [
        ("Data", "Titik banjir + non-banjir dibaca dari CSV (kolom X, Y, Banjir + faktor). Pembuatan titik non-banjir dan "
                 "ekstraksi nilai faktor dilakukan DI LUAR script ini (SIG/GEE)."),
        ("Asimetri waktu", "Script TIDAK menguji perlakuan waktu yang berbeda antara titik banjir dan non-banjir; "
                           "nilai faktor non-banjir = apa pun yang ada di CSV."),
        ("Blok spasial", f"Metode blok '{BLOCK_METHOD}' (N_BLOCKS={N_BLOCKS}, seed {SEED}); blok < {MIN_BLOCK_POINTS} titik "
                         "digabung ke blok terdekat."),
        ("CV luar", f"{K_OUTER}-fold StratifiedGroupKFold berbasis blok, diulang {N_REPEATS}x (seed {SEED}+repeat). "
                    f"Titik training dalam {BUFFER_M} m dari titik test dibuang. Prediksi OOF dirata-ratakan antar-repeat."),
        ("CV dalam", f"Di dalam training set tiap fold luar: {K_INNER}-fold spatial block CV untuk seleksi fitur & tuning; "
                     f"buffer {BUFFER_M} m juga diterapkan antara training-dalam dan validasi-dalam."),
        ("Seleksi fitur", f"Exhaustive search kombinasi {list(COMBO_SIZES)} fitur (AUC rata-rata inner CV); ukuran yang lebih "
                          f"besar dipakai hanya jika AUC naik >= {PARSIMONY_DELTA}."),
        ("Binning (SE)", f"{N_BINS} kelas kuantil dari data training; batas kuantil kembar digabung (kelas bisa < {N_BINS}); "
                         "nilai di luar rentang training masuk kelas terluar. ASPECT = 8 arah mata angin + kelas datar."),
        ("FR / encoding", "FR dihitung dari data training saja. Baris training dikodekan dengan FR yang dihitung dari label "
                          "baris training itu sendiri (in-sample, TIDAK cross-fitted); baris test/validasi dikodekan dengan FR "
                          "training. Kelas yang tidak ada di training -> FR netral 1.0; kelas tanpa banjir -> FR = 0."),
        ("SE", "Bobot dari entropi Shannon atas FR (E = -(1/ln k) sum p ln p; D = 1-E; W = D/sum D); FSI = sum W*FR. "
               "Keluaran SE diubah jadi probabilitas lewat Platt scaling (regresi logistik pada FSI data training), "
               "BUKAN min-max."),
        ("RF", f"sklearn RandomForestClassifier (random_state={SEED}); probabilitas = rata-rata probabilitas kelas antar pohon. "
               f"Kategorik di-encode FR, kontinu nilai mentah. Grid: {RF_GRID}."),
        ("GNB", f"Fitur distandardisasi (StandardScaler dari data training) lalu GaussianNB; var_smoothing dituning "
                f"({len(GNB_GRID['var_smoothing'])} nilai, 1e-9 .. 1)."),
        ("Evaluasi", f"AUC, PR-AUC, Brier dengan CI block bootstrap ({N_BOOT} resample; bootstrap titik jika blok < 10). "
                     "Uji berpasangan: paired block bootstrap + DeLong. DeLong mengabaikan klaster spasial (anti-konservatif) "
                     "-> utamakan paired block bootstrap."),
        ("3 level evaluasi", "L1 = semua titik (summary_CI); L2 = subset jarak jalan >= jarak minimum titik non-banjir "
                             "(common_support_CI); L3 = peta akhir dari model yang dilatih pada seluruh data -> hanya deskriptif "
                             "(area_per_kelas, banjir_per_kelas_OOF), BUKAN validasi independen."),
        ("Moran", f"Moran's I label & residual (k={MORAN_K} tetangga terdekat, {N_PERM_MORAN} permutasi) + correlogram."),
        ("InaRISK/BNPB", "Nilai raster BNPB diselaraskan ke MASTER_GRID (bilinear, nodata=0, clip 0-1, mask DAS), lalu "
                         "di-sample ke titik dan dibandingkan dengan AUC (rank-based)."),
        ("Peta", "Semua raster disejajarkan ke MASTER_GRID (reproject bilinear bila tidak sejajar); LC & tanah dirasterisasi "
                 "dari shapefile (bukan raster nilai FR); piksel yang NaN pada faktor apa pun dibuang. NDVI/NDBI/LC mengikuti "
                 "MAP_YEARS, faktor lain (termasuk CH10HARI) dibaca dari RASTER_DIR (statis)."),
    ]
    return pd.DataFrame(n, columns=["topik", "yang_dilakukan_script"])


# ---------- analisis tambahan dari prediksi OOF (TANPA mengulang nested CV) ----------
def _boot_delta(y, a, b, idxs):
    d_obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    ds = []
    for idx in idxs:
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        ds.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    ds = np.array(ds)
    z, p_dl = delong_test(y, a, b)
    return dict(delta_auc=d_obs, ci_low=np.percentile(ds, 2.5), ci_high=np.percentile(ds, 97.5),
                p_boot=float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))), p_delong=p_dl, boot_n=len(ds))


def _common_mask(d):
    d0 = COMMON_SUPPORT_MIN_DIST
    if d0 is None:
        d0 = float(d.loc[d[TARGET] == 0, ROAD_FEATURE].min())
    return (d[ROAD_FEATURE] >= d0).to_numpy(), d0


def _subset_metrics(d, mask):
    ys = d[TARGET].to_numpy(int)[mask]
    bs = d["BLOCK"].to_numpy()[mask]
    scores = {m: d[m].to_numpy(float)[mask] for m in MODELS3 + ["BNPB"] if m in d.columns and d[m].notna().all()}
    ci, _ = pooled_metrics_ci(ys, scores, bs)
    return ci[ci["metric"].isin(["AUC", "PR_AUC"])]


def strata_table(dp):
    """AUC model & InaRISK per strata satu variabel (default jarak ke sungai): menguji dugaan bahwa InaRISK (GFI)
    lebih cocok untuk banjir sungai daripada genangan perkotaan."""
    col = STRATA_COL
    v = dp[col].to_numpy(float)
    edges = (np.asarray(STRATA_EDGES, float) if STRATA_EDGES
             else np.unique(np.quantile(v, np.linspace(0, 1, STRATA_N + 1))))
    if len(edges) < 3:
        return pd.DataFrame()
    cat = pd.cut(pd.Series(v, index=dp.index), edges, include_lowest=True)
    y = dp[TARGET].to_numpy(int)
    has_bn = "BNPB" in dp.columns and dp["BNPB"].notna().all()
    rows = []
    for iv in cat.cat.categories:
        mask = (cat == iv).to_numpy()
        n1, n0 = int(y[mask].sum()), int((1 - y[mask]).sum())
        base = dict(variable=col, stratum=str(iv), n=int(mask.sum()), n_flood=n1, n_nonflood=n0)
        if has_bn and n1 > 0:
            b = dp["BNPB"].to_numpy(float)[mask & (y == 1)]
            base.update(inarisk_recall_gt0=float((b > 0).mean()), inarisk_recall_ge_0_5=float((b >= 0.5).mean()),
                        inarisk_mean_at_flood_points=float(b.mean()))
        if min(n1, n0) < STRATA_MIN_PER_CLASS:
            base["note"] = f"kelas minoritas < {STRATA_MIN_PER_CLASS} titik -> AUC tidak dihitung"
            rows.append(base)
            continue
        for _, r in _subset_metrics(dp, mask).iterrows():
            rr = dict(base)
            rr.update(model=r["model"], metric=r["metric"], estimate=r["estimate"], ci_low=r["ci_low"],
                      ci_high=r["ci_high"], ci_method=r["ci_method"])
            rows.append(rr)
    return pd.DataFrame(rows)


def flood_type_tables(dp):
    """Opsional: aktif jika FLOOD_TYPE_COL ada di CSV. AUC per jenis banjir (titik banjir jenis tsb + SEMUA non-banjir)."""
    col = FLOOD_TYPE_COL
    if not col or col not in dp.columns:
        return {}
    y = dp[TARGET].to_numpy(int)
    typ = dp[col].astype(str).to_numpy()
    cnt = (pd.Series(typ[y == 1]).value_counts().rename_axis("jenis").reset_index(name="n_titik_banjir"))
    rows = []
    for t in cnt["jenis"]:
        mask = (y == 0) | (typ == t)
        n1, n0 = int(((typ == t) & (y == 1)).sum()), int((y == 0).sum())
        base = dict(jenis=t, n_flood=n1, n_nonflood=n0)
        if n1 < STRATA_MIN_PER_CLASS:
            base["note"] = f"< {STRATA_MIN_PER_CLASS} titik banjir -> AUC tidak dihitung"
            rows.append(base)
            continue
        for _, r in _subset_metrics(dp, mask).iterrows():
            rr = dict(base)
            rr.update(model=r["model"], metric=r["metric"], estimate=r["estimate"], ci_low=r["ci_low"],
                      ci_high=r["ci_high"], ci_method=r["ci_method"])
            rows.append(rr)
    return {"x_flood_type_counts": cnt, "x_flood_type_AUC": pd.DataFrame(rows)}


def run_extras(df, ds):
    """ds = {skenario: d_OOF}. Hasil: ΔAUC berpasangan (+CI) antar model per skenario & per subset,
    ΔAUC antar skenario per model, AUC per strata sungai, AUC per jenis banjir (opsional)."""
    out = {}
    names = list(ds)
    common = sorted(set.intersection(*[set(d.index) for d in ds.values()]))
    D = {n: d.loc[common] for n, d in ds.items()}
    base = D[names[0]]
    y = base[TARGET].to_numpy(int)
    blocks = base["BLOCK"].to_numpy()
    subsets = {"all_points": np.ones(len(y), dtype=bool)}
    if ROAD_FEATURE in base.columns:
        mask, d0 = _common_mask(base)
        subsets[f"{ROAD_FEATURE}>={d0:.1f}m"] = mask
    rows_pair, rows_cross = [], []
    for sname, mask in subsets.items():
        ys, bs = y[mask], blocks[mask]
        if mask.sum() < 20 or len(np.unique(ys)) < 2:
            continue
        idxs, use_block = bootstrap_indices(bs, N_BOOT, SEED)
        meth = "blok" if use_block else "titik (blok < 10)"
        for scen in names:
            dd = D[scen]
            scores = {m: dd[m].to_numpy(float)[mask] for m in MODELS3}
            if "BNPB" in dd.columns and dd["BNPB"].notna().all():
                scores["BNPB"] = dd["BNPB"].to_numpy(float)[mask]
            t = pairwise_tests(ys, scores, idxs)
            t.insert(0, "scenario", scen)
            t.insert(0, "subset", sname)
            t["n"], t["n_flood"], t["ci_method"] = int(mask.sum()), int(ys.sum()), meth
            rows_pair.append(t)
        for m in MODELS3:
            for a, b in itertools.combinations(names, 2):
                r = _boot_delta(ys, D[a][m].to_numpy(float)[mask], D[b][m].to_numpy(float)[mask], idxs)
                rows_cross.append(dict(subset=sname, model=m, comparison=f"{a} - {b}", n=int(mask.sum()),
                                       n_flood=int(ys.sum()), ci_method=meth, **r))
    if rows_pair:
        out["x_pairwise_AUC"] = pd.concat(rows_pair, ignore_index=True)
    if rows_cross:
        out["x_scenario_delta_AUC"] = pd.DataFrame(rows_cross)
    prim = PRIMARY_SCENARIO if PRIMARY_SCENARIO in D else names[0]
    dp = D[prim]
    if STRATA_COL in dp.columns:
        st = strata_table(dp)
        if len(st):
            out[f"x_strata_{STRATA_COL}"] = st
    out.update(flood_type_tables(dp))
    return out


def evaluation_levels(results):
    """Satu tabel ringkas L1 (semua titik) vs L2 (subset jarak jalan bersama) per skenario & model."""
    rows = []
    for scen, (tables, _) in results.items():
        if tables is None:
            continue
        s = tables["summary_CI"]
        for _, r in s[s["metric"].isin(["AUC", "PR_AUC"])].iterrows():
            rows.append(dict(scenario=scen, level="L1: semua titik", subset="semua titik", model=r["model"],
                             metric=r["metric"], estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                             ci_method=r["ci_method"]))
        cs = tables.get("common_support_CI")
        if cs is not None:
            for _, r in cs[cs["metric"].isin(["AUC", "PR_AUC"])].iterrows():
                rows.append(dict(scenario=scen, level="L2: subset jarak jalan bersama", subset=r["subset"],
                                 model=r["model"], metric=r["metric"], estimate=r["estimate"], ci_low=r["ci_low"],
                                 ci_high=r["ci_high"], ci_method=r["ci_method"]))
    return pd.DataFrame(rows)


def export_fold_assignments(df, oof, path):
    """Tabel titik -> blok -> fold uji tiap repeat (untuk dibagikan bersama kode)."""
    t = df[["CSV_ROW", X_COL, Y_COL, TARGET, "BLOCK"]].copy()
    t.insert(0, "idx", t.index)
    for r in sorted(oof["repeat"].unique()):
        s = oof[oof["repeat"] == r].drop_duplicates("idx").set_index("idx")["outer"]
        t[f"test_fold_repeat{r}"] = t.index.map(s)
    t.to_csv(path, index=False)
    return t


# =====================================================================
# 13. MAIN
# =====================================================================
def write_excel(all_tables, path):
    def _write(p):
        used = set()
        with pd.ExcelWriter(p, engine="openpyxl") as xw:
            for name, t in all_tables.items():
                s, k = name[:31], 1
                while s in used:
                    suf = f"~{k}"
                    s, k = name[:31 - len(suf)] + suf, k + 1
                used.add(s)
                t.to_excel(xw, sheet_name=s, index=False)
    try:
        _write(path)
    except PermissionError:
        alt = path.replace(".xlsx", f"_{time.strftime('%H%M%S')}.xlsx")
        log(f"  [PERINGATAN] {path} sedang dibuka di Excel -> ditulis ke {alt}")
        _write(alt)


def config_table():
    keys = ["SEED", "BLOCK_METHOD", "N_BLOCKS", "MIN_BLOCK_POINTS", "K_OUTER", "N_REPEATS", "K_INNER",
            "BUFFER_M", "N_BINS", "COMBO_SIZES", "PARSIMONY_DELTA", "RF_SEARCH_PARAMS", "RF_GRID",
            "N_PERM_IMP", "N_BOOT", "N_PERM_MORAN", "MORAN_K", "THRESHOLDS", "ROAD_RADII", "MAP_YEARS"]
    rows = [dict(parameter=k, value=str(globals()[k])) for k in keys]
    rows.append(dict(parameter="GNB_GRID var_smoothing", value=f"{len(GNB_GRID['var_smoothing'])} nilai, 1e-9 .. 1"))
    return pd.DataFrame(rows)


def _opt(prefix):
    for a in sys.argv:
        if a.startswith(prefix + "="):
            return a.split("=", 1)[1]
    return None


def main():
    global OUT_DIR, DATA_CSV, N_REPEATS, N_BOOT, N_PERM_MORAN, N_PERM_IMP
    argv = sys.argv
    if _opt("--data"):
        DATA_CSV = _opt("--data")
    if _opt("--out"):
        OUT_DIR = _opt("--out")
    if "--quick" in argv:
        OUT_DIR += "_quick"
        N_REPEATS, N_BOOT, N_PERM_MORAN, N_PERM_IMP = 1, 300, 99, 3
        log("MODE --quick: 1 repeat, bootstrap/permutasi kecil -> hasil hanya untuk uji, bukan untuk artikel")
    FORCE["redo"] = "--redo" in argv
    FORCE["redo_maps"] = "--redo-maps" in argv
    extras_only = "--extras-only" in argv
    if "--fresh" in argv:
        for sub in ("checkpoints", "models", "stage_cache"):
            shutil.rmtree(os.path.join(OUT_DIR, sub), ignore_errors=True)
        log("--fresh: checkpoint, model tersimpan, dan cache tahapan dihapus")
    os.makedirs(OUT_DIR, exist_ok=True)
    t_all = time.time()

    df = load_data()
    bq = block_qc(df)
    bq.to_csv(os.path.join(OUT_DIR, "block_QC.csv"), index=False)
    log(f"Blok: {len(bq)} | titik/blok median {bq['n'].median():.0f} (min {bq['n'].min()}, max {bq['n'].max()}) | "
        f"banjir/blok min {bq['n_flood'].min()}, maks {bq['n_flood'].max()}")
    all_tables = {"block_QC": bq, "config": config_table(), "pipeline_notes": pipeline_notes_table()}
    all_tables.update(descriptive_tables(df))

    if "--maps-only" in argv:
        # lompat langsung ke peta: pakai checkpoint nested CV + model final yang sudah tersimpan
        feats = scenario_features(PRIMARY_SCENARIO)
        oof, _, _, _ = run_nested(df, feats, PRIMARY_SCENARIO)
        d = oof_to_d(df, oof)
        sel, models = fit_final(df, feats, PRIMARY_SCENARIO)
        msig = signature(df, feats)
        for year in MAP_YEARS:
            run_maps(df, d, sel, models, year, os.path.join(OUT_DIR, "maps", str(year)), sig=msig)
        log(f"SELESAI (hanya peta) dalam {(time.time() - t_all) / 60:.1f} menit")
        return

    if not extras_only:
        asm_dir = os.path.join(OUT_DIR, "assumptions")
        asm_files = [os.path.join(asm_dir, f) for f in
                     ("assumption_hist_kde.png", "assumption_qq.png", "assumption_spearman.png")]
        asm = stage("assumptions",
                    _hash_obj(df[CAT_FEATURES + CONT_FEATURES + [TARGET]], ASSUMPTION_RHO, "v1"),
                    lambda: gnb_assumptions(df, asm_dir), asm_files)
        all_tables.update(asm)
        if "--assumptions-only" in argv:
            write_excel(all_tables, os.path.join(OUT_DIR, "RESULTS.xlsx"))
            log("SELESAI (hanya uji asumsi)")
            return

    if ROAD_FEATURE in df.columns:
        q = pd.cut(df[ROAD_FEATURE], [-1, 10, 33, 50, 100, 200, 1e9])
        dz = pd.crosstab(q, df[TARGET]).rename(columns={0: "non_banjir", 1: "banjir"}).reset_index()
        dz.columns = ["kelas_jarak_jalan_m"] + list(dz.columns[1:])
        dz["kelas_jarak_jalan_m"] = dz["kelas_jarak_jalan_m"].astype(str)
        all_tables["design_road_distance"] = dz
        log("Distribusi jarak ke jalan per kelas (cek pemisahan oleh desain sampling):\n" + dz.to_string(index=False))

    results, oofs = {}, {}
    for name in SCENARIOS:
        feats = scenario_features(name)
        if feats is None or any(f not in df.columns for f in feats):
            log(f"Skenario '{name}' dilewati (kolom fitur tidak tersedia).")
            continue
        full = (name == PRIMARY_SCENARIO)
        oof, fold_df, sel_df, imp_df = run_nested(df, feats, name)   # iterasi yang sudah ada dimuat dari checkpoint
        oofs[name] = oof
        odir = os.path.join(OUT_DIR, name)
        if extras_only:
            results[name] = (None, oof_to_d(df, oof))
            continue
        rsig = _hash_obj(df, oof[["idx", "repeat", "outer", "SE", "RF", "GNB"]], fold_df, sel_df, imp_df,
                         dict(N_BOOT=N_BOOT, N_PERM_MORAN=N_PERM_MORAN, MORAN_K=MORAN_K, EDGES=CORRELOGRAM_EDGES,
                              TH=THRESHOLDS, CS=COMMON_SUPPORT_MIN_DIST, RF=ROAD_FEATURE, full=full, SEED=SEED,
                              v="report-1"))
        rfiles = [os.path.join(odir, "OOF_PREDICTIONS.csv")]
        if full:
            rfiles += [os.path.join(odir, f) for f in ("calibration.png", "roc_pr.png", "moran_correlogram.png",
                                                       "omission_commission.png", "feature_stability.png")]
        tables, d = stage(f"report_{name}", rsig,
                          lambda: scenario_report(df, oof, fold_df, sel_df, imp_df, name, odir, full=full), rfiles)
        for k, t in tables.items():
            all_tables[f"{name}__{k}"] = t
        results[name] = (tables, d)

    if PRIMARY_SCENARIO in oofs:
        fa = export_fold_assignments(df, oofs[PRIMARY_SCENARIO], os.path.join(OUT_DIR, "fold_assignments.csv"))
        log(f"fold_assignments.csv ditulis ({len(fa)} titik, {fa.filter(like='test_fold').shape[1]} repeat)")

    if results:
        ds = {n: r[1] for n, r in results.items()}
        xsig = _hash_obj(df, *[ds[n][MODELS3] for n in ds],
                         dict(names=list(ds), N_BOOT=N_BOOT, SEED=SEED, STRATA_COL=STRATA_COL, STRATA_N=STRATA_N,
                              STRATA_EDGES=STRATA_EDGES, MINC=STRATA_MIN_PER_CLASS, FT=FLOOD_TYPE_COL,
                              RF=ROAD_FEATURE, CS=COMMON_SUPPORT_MIN_DIST, v="extras-1"))
        extras = stage("extras", xsig, lambda: run_extras(df, ds))
        xdir = os.path.join(OUT_DIR, "extras")
        os.makedirs(xdir, exist_ok=True)
        for k, t in extras.items():
            all_tables[k] = t
            t.to_csv(os.path.join(xdir, f"{k}.csv"), index=False)
        if not extras_only:
            lv = evaluation_levels(results)
            all_tables["evaluation_levels"] = lv
            lv.to_csv(os.path.join(xdir, "evaluation_levels.csv"), index=False)

    if extras_only:
        write_excel({k: v for k, v in all_tables.items()
                     if k.startswith("x_") or k in ("duplicate_check", "fr_class_report", "fr_feature_summary",
                                                    "descriptive_by_class", "pipeline_notes", "block_QC")},
                    os.path.join(OUT_DIR, "EXTRAS.xlsx"))
        log(f"SELESAI (hanya analisis tambahan) dalam {(time.time() - t_all) / 60:.1f} menit")
        return

    rows = []
    for name, (tables, _) in results.items():
        s = tables["summary_CI"]
        s = s[s["metric"] == "AUC"].copy()
        s.insert(0, "scenario", name)
        rows.append(s)
    if rows:
        all_tables["scenario_comparison_AUC"] = pd.concat(rows, ignore_index=True)

    sel = models = None
    if PRIMARY_SCENARIO in results:
        sel, models = fit_final(df, scenario_features(PRIMARY_SCENARIO), PRIMARY_SCENARIO)
        all_tables["final_model_selection"] = selection_table(sel)
    write_excel(all_tables, os.path.join(OUT_DIR, "RESULTS.xlsx"))
    log(f"RESULTS.xlsx ditulis di {OUT_DIR}")

    if "--maps" in argv and models is not None:
        msig = signature(df, scenario_features(PRIMARY_SCENARIO))
        for year in MAP_YEARS:
            run_maps(df, results[PRIMARY_SCENARIO][1], sel, models, year,
                     os.path.join(OUT_DIR, "maps", str(year)), sig=msig)
    log(f"SELESAI dalam {(time.time() - t_all) / 60:.1f} menit")


if __name__ == "__main__":
    # agar model yang di-pickle bisa dimuat ulang (modul dicatat sebagai nama file script ini);
    # nama lama (FSM_PIPELINE / JPSL) juga didaftarkan supaya model hasil run sebelumnya tetap terbaca.
    _mod = os.path.splitext(os.path.basename(__file__))[0]
    for _alias in {_mod, "FSM_PIPELINE", "JPSL"}:
        sys.modules.setdefault(_alias, sys.modules["__main__"])
    for _c in (FRFeature, SEModel, MLModel):
        _c.__module__ = _mod
    main()
