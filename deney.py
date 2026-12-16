#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Görüntü Yeniden Üretme Probleminde Metasezgisel Algoritmaların Karşılaştırılması
===============================================================================

Tek dosyalık deney + analiz betiği.

Komutlar
--------
  python deney.py selftest                    # SSIM doğrulaması + algoritma testleri (~1 dk)
  python deney.py quick --images a b c        # küçük ölçekli uçtan uca deneme (~2-5 dk)
  python deney.py all   --images a b c        # TAM deney + analiz (asıl koşu)
  python deney.py run   --images a b c        # yalnızca deney (kaldığı yerden devam eder)
  python deney.py analyze                     # yalnızca analiz (tablolar + grafikler)

Ayrıntılar için README.md dosyasına bakınız.
"""

import os

# Süreç düzeyinde paralellik kullanılır; BLAS/OpenMP iş parçacıklarının çakışmasını önle.
# (numpy/scipy import edilmeden ÖNCE ayarlanmalıdır.)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import argparse
import json
import time
import math
import glob
import platform
import hashlib
import traceback
import datetime
import concurrent.futures as cf
import multiprocessing as mp

import numpy as np
from scipy.ndimage import gaussian_filter

# =============================================================================
# 1. DENEY YAPILANDIRMASI
# =============================================================================

PALETTE = np.array([0.0, 0.5, 1.0])          # siyah, gri, beyaz
TONE_NAMES = ["Siyah (0.0)", "Gri (0.5)", "Beyaz (1.0)"]

FULL_CONFIG = dict(
    resolutions=[16, 32, 64],
    pops=[50, 100],
    iters=[500, 1000, 5000],
    runs=30,
    master_seed=20261022,
    encoding="shifted",       # "shifted" (önerilen) veya "ordinal"
    ssim_sigma=1.2,
    ssim_truncate=3.5,
    success_thresholds=[0.01, 0.05],
)

QUICK_CONFIG = dict(FULL_CONFIG, resolutions=[16, 32], pops=[20], iters=[50, 100], runs=3)

DEFAULT_LABELS = ["Görüntü 1 (gri ağırlıklı)",
                  "Görüntü 2 (siyah ağırlıklı)",
                  "Görüntü 3 (beyaz ağırlıklı)",
                  "Görüntü 4 (doğal görüntü)"]

# Algoritma sırası tablolarda ve grafiklerde bu sırayla görünür.
ALGO_ORDER = ["GA", "DE", "PSO", "WOA", "MFO", "SMA", "DE-H", "EA"]

ALGO_INFO = {
    "GA": dict(
        label="GA", t_dependent=False,
        ref="Holland (1975); Goldberg (1989); Syswerda (1989)",
        params="Nesilsel GA; ikili turnuva seçimi (k=2); uniform çaprazlama (pc=0.9); "
               "rastgele sıfırlama mutasyonu (pm=1/D); elitizm=1"),
    "DE": dict(
        label="DE", t_dependent=False,
        ref="Storn & Price (1997)",
        params="DE/rand/1/bin; F=0.5; CR=0.9; birebir (≤) açgözlü seçim"),
    "PSO": dict(
        label="PSO", t_dependent=True,
        ref="Kennedy & Eberhart (1995); Shi & Eberhart (1998, 1999)",
        params="Global-best PSO; w: 0.9→0.4 doğrusal; c1=c2=2.0; Vmax=(ub−lb)=1.0"),
    "WOA": dict(
        label="WOA", t_dependent=True,
        ref="Mirjalili & Lewis (2016)",
        params="a: 2→0 doğrusal; a2: −1→−2; b=1; A, C, l, p ajan başına skaler (orijinal kod)"),
    "MFO": dict(
        label="MFO", t_dependent=True,
        ref="Mirjalili (2015)",
        params="b=1; a: −1→−2; alev sayısı = round(N − t(N−1)/T); alevler = önceki alevler ∪ güncel güveler"),
    "SMA": dict(
        label="SMA", t_dependent=True,
        ref="Li, Chen, Wang, Heidari & Mirjalili (2020)",
        params="z=0.03; a=arctanh(1−t/T); b=1−t/T; W ve p orijinal denklemlerle"),
    "DE-H": dict(
        label="DE-H", t_dependent=False,
        ref="Yazarların hibrit DE varyantı (ön çalışma)",
        params="%70 DE/rand/1 + %30 DE/current-to-best/1; F=0.8, CR=0.6; "
               "%10 olasılıkla F∈U(0.1,1), CR∈U(0,1); binom çaprazlama"),
    "EA": dict(
        label="(1+λ)-EA", t_dependent=False,
        ref="Jansen, De Jong & Wegener (2005) — referans/temel yöntem",
        params="λ=N; rastgele sıfırlama mutasyonu (pm=1/D); (1+λ) seçimi (≤)"),
}

# Ortak deney koşulları (makaledeki yöntem bölümüne aktarılmak üzere)
COMMON_SETTINGS = [
    ("Arama uzayı", "Sürekli [0,1]^D, D = piksel sayısı (H×W)"),
    ("Kod çözme", "Her boyut eşit genişlikte 3 aralığa bölünür ([0,1/3), [1/3,2/3), [2/3,1]); "
                  "'shifted' kodlamada her pikselin ton sırası koşuya özgü rastgele döndürülür"),
    ("Sınır kuralı", "Tüm algoritmalarda [0,1] aralığına kırpma (clip)"),
    ("Uygunluk", "1 − SSIM (Gauss pencereli, σ=1.2, data_range=1, örneklem dışı kovaryans)"),
    ("Değerlendirme bütçesi", "Her algoritma: N (başlangıç) + T×N fonksiyon değerlendirmesi"),
    ("Başlangıç popülasyonu", "Her koşuda tüm algoritmalar için ortak, U(0,1) ile üretilir"),
    ("Güncelleme şeması", "Senkron (nesil bazlı): tüm adaylar üretilir, sonra toplu değerlendirilir"),
    ("En iyi çözüm", "Koşu boyunca değerlendirilmiş tüm adaylar içindeki en iyi (best-so-far)"),
]

COST_PER_EVAL = {16: 1.0, 32: 3.5, 64: 14.0}   # göreli maliyet (ETA tahmini için)


# =============================================================================
# 2. YARDIMCILAR
# =============================================================================

def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h:d} sa {m:02d} dk {s:02d} sn" if h else f"{m:d} dk {s:02d} sn"


class Logger:
    def __init__(self, path=None):
        self.path = path

    def __call__(self, *msg):
        line = f"[{now_str()}] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def resample_bicubic():
    from PIL import Image
    return getattr(Image, "Resampling", Image).BICUBIC


def load_gray(path):
    from PIL import Image
    return Image.open(path).convert("L")


def load_target(path, res):
    """Gri tona çevir → res×res boyutlandır (bicubic) → en yakın palet tonuna kuantize et."""
    im = load_gray(path).resize((res, res), resample_bicubic())
    a = np.asarray(im, dtype=np.float64) / 255.0
    idx = np.argmin(np.abs(a[..., None] - PALETTE[None, None, :]), axis=-1)
    return PALETTE[idx]


def tone_fractions(img):
    flat = np.asarray(img).ravel()
    return [float(np.mean(np.isclose(flat, v))) for v in PALETTE]


def stable_int(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


# =============================================================================
# 3. TOPLU (BATCH) SSIM — skimage.structural_similarity ile birebir aynı ayarlar
# =============================================================================

class SSIMBatch:
    """
    skimage.metrics.structural_similarity(target, y, data_range=1.0,
        gaussian_weights=True, sigma=1.2, use_sample_covariance=False)
    ile aynı sonucu, bir aday yığını (B,H,W) için tek seferde hesaplar.
    """

    def __init__(self, target, sigma=1.2, truncate=3.5):
        self.t = np.asarray(target, dtype=np.float64)
        self.sigma = float(sigma)
        self.truncate = float(truncate)
        r = int(self.truncate * self.sigma + 0.5)
        self.pad = r                                  # win_size = 2r+1, pad = (win_size-1)//2
        if 2 * self.pad >= min(self.t.shape):
            raise ValueError("Görüntü SSIM penceresi için çok küçük.")
        self.C1 = (0.01 * 1.0) ** 2
        self.C2 = (0.03 * 1.0) ** 2
        self.ux = self._f2(self.t)
        self.vx = self._f2(self.t * self.t) - self.ux * self.ux

    def _f2(self, z):
        return gaussian_filter(z, sigma=self.sigma, truncate=self.truncate, mode="reflect")

    def _f3(self, z):
        return gaussian_filter(z, sigma=(0.0, self.sigma, self.sigma),
                               truncate=self.truncate, mode="reflect")

    def __call__(self, Y):
        Y = np.asarray(Y, dtype=np.float64)
        uy = self._f3(Y)
        vy = self._f3(Y * Y) - uy * uy
        vxy = self._f3(self.t[None] * Y) - self.ux[None] * uy
        ux = self.ux[None]
        vx = self.vx[None]
        S = ((2 * ux * uy + self.C1) * (2 * vxy + self.C2)) / \
            ((ux * ux + uy * uy + self.C1) * (vx + vy + self.C2))
        p = self.pad
        return S[:, p:-p, p:-p].mean(axis=(1, 2))


# =============================================================================
# 4. PROBLEM TANIMI
# =============================================================================

class Problem:
    """
    x ∈ [0,1]^D  →  her boyut 3 eşit aralığa bölünür  →  ton indeksi  →  palet değeri.
    'shifted' kodlamada her pikselin ton sırası (siyah/gri/beyaz) koşuya özgü bir
    rastgele döndürme ile karıştırılır. Böylece hedef görüntü arama uzayının merkezine,
    orijine ya da köşelerine sistematik olarak yerleşmez ve algoritmaların yapısal
    (merkez/orijin/sınır) yatkınlıkları sonuçları etkilemez (kaydırılmış optimum ilkesi).
    """

    def __init__(self, target, shift, sigma=1.2, truncate=3.5):
        self.target = np.asarray(target, dtype=np.float64)
        self.H, self.W = self.target.shape
        self.D = self.H * self.W
        self.ssim = SSIMBatch(self.target, sigma, truncate)
        shift = np.asarray(shift, dtype=np.int64).ravel()
        self.lut = PALETTE[(np.arange(3)[None, :] + shift[:, None]) % 3]     # (D,3)
        self._ar = np.arange(self.D)[None, :]
        self.nfe = 0

    def decode(self, X):
        X = np.atleast_2d(X)
        idx = np.clip((X * 3.0).astype(np.int64), 0, 2)
        return self.lut[self._ar, idx]                                        # (B,D)

    def decode_img(self, x):
        return self.decode(x)[0].reshape(self.H, self.W)

    def evaluate(self, X):
        X = np.atleast_2d(X)
        self.nfe += X.shape[0]
        imgs = self.decode(X).reshape(-1, self.H, self.W)
        return 1.0 - self.ssim(imgs)


class Recorder:
    """Her iterasyonda değerlendirilen TÜM adayları görür; best-so-far geçmişini tutar."""

    def __init__(self, T, checkpoints):
        self.hist = np.full(T + 1, np.nan)
        self.cp = set(int(c) for c in checkpoints)
        self.snap, self.snap_time, self.snap_nfe = {}, {}, {}
        self.best_f = np.inf
        self.best_x = None
        self.t0 = time.perf_counter()
        self.prob = None

    def __call__(self, t, X, F):
        i = int(np.argmin(F))
        if F[i] < self.best_f:
            self.best_f = float(F[i])
            self.best_x = np.array(X[i], copy=True)
        self.hist[t] = self.best_f
        if t in self.cp:
            self.snap[t] = self.best_x.copy()
            self.snap_time[t] = time.perf_counter() - self.t0
            self.snap_nfe[t] = self.prob.nfe if self.prob is not None else -1


def clip01(X):
    return np.clip(X, 0.0, 1.0)


# =============================================================================
# 5. ALGORİTMALAR
#    Ortak imza: algo(prob, X, F, T, rng, rec)
#    X: (N,D) başlangıç popülasyonu, F: uygunlukları (zaten değerlendirilmiş, rec(0) çağrılmış)
#    Her iterasyonda TAM OLARAK N yeni aday değerlendirilir.
# =============================================================================

def algo_ga(prob, X, F, T, rng, rec, pc=0.9, pm=None, elite=1, k=2):
    N, D = X.shape
    pm = 1.0 / D if pm is None else pm
    X, F = X.copy(), F.copy()
    ar2 = np.arange(2 * N)
    for t in range(1, T + 1):
        # İkili turnuva seçimi: 2N ebeveyn
        cand = rng.integers(0, N, size=(2 * N, k))
        win = cand[ar2, np.argmin(F[cand], axis=1)]
        P1, P2 = X[win[:N]], X[win[N:]]
        # Uniform çaprazlama (pc olasılıkla)
        do = rng.random(N) < pc
        swap = (rng.random((N, D)) < 0.5) & do[:, None]
        C = np.where(swap, P2, P1)
        # Rastgele sıfırlama mutasyonu
        mut = rng.random((N, D)) < pm
        C = np.where(mut, rng.random((N, D)), C)
        Fc = prob.evaluate(C)
        rec(t, C, Fc)
        # Elitizm: en kötü 'elite' çocuk yerine önceki neslin en iyileri
        e_idx = np.argsort(F)[:elite]
        w_idx = np.argsort(Fc)[::-1][:elite]
        C[w_idx] = X[e_idx]
        Fc[w_idx] = F[e_idx]
        X, F = C, Fc


def _three_distinct(rng, N):
    R = rng.random((N, N))
    np.fill_diagonal(R, np.inf)
    idx = np.argpartition(R, 3, axis=1)[:, :3]
    return idx[:, 0], idx[:, 1], idx[:, 2]


def algo_de(prob, X, F, T, rng, rec, Fw=0.5, CR=0.9):
    N, D = X.shape
    X, F = X.copy(), F.copy()
    ar = np.arange(N)
    for t in range(1, T + 1):
        r1, r2, r3 = _three_distinct(rng, N)
        V = clip01(X[r1] + Fw * (X[r2] - X[r3]))
        cross = rng.random((N, D)) < CR
        cross[ar, rng.integers(0, D, N)] = True
        U = np.where(cross, V, X)
        Fu = prob.evaluate(U)
        rec(t, U, Fu)
        imp = Fu <= F
        X[imp] = U[imp]
        F[imp] = Fu[imp]


def algo_de_h(prob, X, F, T, rng, rec, F_base=0.8, CR_base=0.6, tau=0.1, p_ctb=0.3):
    N, D = X.shape
    X, F = X.copy(), F.copy()
    ar = np.arange(N)
    for t in range(1, T + 1):
        best = X[int(np.argmin(F))]
        Fi = np.where(rng.random(N) < tau, 0.1 + 0.9 * rng.random(N), F_base)[:, None]
        CRi = np.where(rng.random(N) < tau, rng.random(N), CR_base)[:, None]
        r1, r2, r3 = _three_distinct(rng, N)
        ctb = (rng.random(N) < p_ctb)[:, None]
        V_ctb = X + Fi * (best[None] - X) + Fi * (X[r1] - X[r2])
        V_rand = X[r1] + Fi * (X[r2] - X[r3])
        V = clip01(np.where(ctb, V_ctb, V_rand))
        cross = rng.random((N, D)) < CRi
        cross[ar, rng.integers(0, D, N)] = True
        U = np.where(cross, V, X)
        Fu = prob.evaluate(U)
        rec(t, U, Fu)
        imp = Fu < F
        X[imp] = U[imp]
        F[imp] = Fu[imp]


def algo_pso(prob, X, F, T, rng, rec, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=1.0):
    N, D = X.shape
    X = X.copy()
    V = rng.uniform(-vmax, vmax, size=(N, D))
    P, PF = X.copy(), F.copy()
    g = int(np.argmin(PF))
    for t in range(1, T + 1):
        w = w_max - (w_max - w_min) * ((t - 1) / max(1, T - 1))
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (P[g][None] - X)
        V = np.clip(V, -vmax, vmax)
        X = clip01(X + V)
        Fx = prob.evaluate(X)
        rec(t, X, Fx)
        imp = Fx < PF
        P[imp] = X[imp]
        PF[imp] = Fx[imp]
        g = int(np.argmin(PF))


def algo_woa(prob, X, F, T, rng, rec, b=1.0):
    N, D = X.shape
    X = X.copy()
    i = int(np.argmin(F))
    leader, leader_f = X[i].copy(), float(F[i])
    arD = np.arange(D)[None, :]
    for t in range(1, T + 1):
        tt = t - 1                                   # orijinal kod: t = 0..Max_iter-1
        a = 2.0 - tt * (2.0 / T)
        a2 = -1.0 + tt * (-1.0 / T)
        r1, r2 = rng.random(N), rng.random(N)
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        l = (a2 - 1.0) * rng.random(N) + 1.0
        p = rng.random(N)
        Xn = np.empty_like(X)
        sp = p >= 0.5
        enc = (p < 0.5) & (np.abs(A) < 1.0)
        srch = (p < 0.5) & (np.abs(A) >= 1.0)
        if sp.any():
            Dl = np.abs(leader[None] - X[sp])
            ll = l[sp][:, None]
            Xn[sp] = Dl * np.exp(b * ll) * np.cos(2.0 * np.pi * ll) + leader[None]
        if enc.any():
            Dl = np.abs(C[enc][:, None] * leader[None] - X[enc])
            Xn[enc] = leader[None] - A[enc][:, None] * Dl
        if srch.any():
            ridx = rng.integers(0, N, size=(int(srch.sum()), D))   # boyut başına rastgele lider
            Xr = X[ridx, arD]
            Dr = np.abs(C[srch][:, None] * Xr - X[srch])
            Xn[srch] = Xr - A[srch][:, None] * Dr
        X = clip01(Xn)
        Fx = prob.evaluate(X)
        rec(t, X, Fx)
        j = int(np.argmin(Fx))
        if Fx[j] < leader_f:
            leader, leader_f = X[j].copy(), float(Fx[j])


def algo_mfo(prob, X, F, T, rng, rec, b=1.0):
    N, D = X.shape
    M = X.copy()
    o = np.argsort(F)
    flames, flames_f = M[o].copy(), F[o].copy()
    arN = np.arange(N)
    for t in range(1, T + 1):
        flame_no = int(math.floor(N - t * ((N - 1) / T) + 0.5))
        flame_no = max(1, min(N, flame_no))
        a = -1.0 + t * (-1.0 / T)
        tt = (a - 1.0) * rng.random((N, D)) + 1.0
        ref = np.minimum(arN, flame_no - 1)
        Fl = flames[ref]
        Dist = np.abs(Fl - M)
        M = clip01(Dist * np.exp(b * tt) * np.cos(2.0 * np.pi * tt) + Fl)
        Fm = prob.evaluate(M)
        rec(t, M, Fm)
        allX = np.vstack([flames, M])
        allF = np.concatenate([flames_f, Fm])
        o = np.argsort(allF, kind="stable")[:N]
        flames, flames_f = allX[o], allF[o]


def algo_sma(prob, X, F, T, rng, rec, z=0.03):
    N, D = X.shape
    X, F = X.copy(), F.copy()
    eps = np.finfo(float).eps
    i = int(np.argmin(F))
    best_x, dest_f = X[i].copy(), float(F[i])
    W = np.ones((N, D))
    arD = np.arange(D)[None, :]
    half = np.arange(N) < (N / 2.0)
    for t in range(1, T + 1):
        order = np.argsort(F, kind="stable")
        sF = F[order]
        bF, wF = float(sF[0]), float(sF[-1])
        S = bF - wF + eps
        val = np.log10((bF - sF) / S + 1.0)                       # [0, log10 2]
        rnd = rng.random((N, D))
        Wsorted = np.where(half[:, None], 1.0 + rnd * val[:, None], 1.0 - rnd * val[:, None])
        W[order] = Wsorted
        if bF < dest_f:
            best_x, dest_f = X[order[0]].copy(), bF
        a = np.arctanh(-(t / T) + 1.0)
        bb = 1.0 - t / T
        p = np.tanh(np.abs(F - dest_f))
        vb = rng.uniform(-a, a, size=(N, D))
        vc = rng.uniform(-bb, bb, size=(N, D))
        r = rng.random((N, D))
        XA = X[rng.integers(0, N, size=(N, D)), arD]
        XB = X[rng.integers(0, N, size=(N, D)), arD]
        Xn = np.where(r < p[:, None], best_x[None] + vb * (W * XA - XB), vc * X)
        reinit = rng.random(N) < z
        if reinit.any():
            Xn[reinit] = rng.random((int(reinit.sum()), D))
        X = clip01(Xn)
        F = prob.evaluate(X)
        rec(t, X, F)


def algo_ea(prob, X, F, T, rng, rec, pm=None):
    N, D = X.shape
    pm = 1.0 / D if pm is None else pm
    i = int(np.argmin(F))
    x, fx = X[i].copy(), float(F[i])
    for t in range(1, T + 1):
        C = np.repeat(x[None], N, axis=0)
        m = rng.random((N, D)) < pm
        C[m] = rng.random(int(m.sum()))
        Fc = prob.evaluate(C)
        rec(t, C, Fc)
        j = int(np.argmin(Fc))
        if Fc[j] <= fx:
            x, fx = C[j].copy(), float(Fc[j])


ALGOS = {"GA": algo_ga, "DE": algo_de, "PSO": algo_pso, "WOA": algo_woa,
         "MFO": algo_mfo, "SMA": algo_sma, "DE-H": algo_de_h, "EA": algo_ea}


# =============================================================================
# 6. İŞ (JOB) TANIMI VE ÇALIŞTIRMA
# =============================================================================

def job_filename(img_key, res, pop, algo, run):
    return f"{img_key}_r{res}_p{pop}_{algo}_run{run:02d}.npz"


def run_seed_seq(cfg, img_idx, res, pop, run):
    return [cfg["master_seed"], img_idx, res, pop, run]


_TARGET_CACHE = {}


def _get_target(path, res):
    key = (path, res)
    if key not in _TARGET_CACHE:
        _TARGET_CACHE[key] = load_target(path, res)
    return _TARGET_CACHE[key]


def run_job(job):
    """Tek bir (görüntü, çözünürlük, popülasyon, algoritma, koşu) işini çalıştırır ve kaydeder."""
    cfg = job["cfg"]
    img_idx, img_key, path = job["img_idx"], job["img_key"], job["path"]
    res, pop, algo, run = job["res"], job["pop"], job["algo"], job["run"]
    out_path = job["out_path"]
    iters = sorted(cfg["iters"])
    target = _get_target(path, res)
    D = res * res

    base = np.random.default_rng(np.random.SeedSequence(run_seed_seq(cfg, img_idx, res, pop, run)))
    X0 = base.random((pop, D))
    if cfg["encoding"] == "shifted":
        shift = base.integers(0, 3, size=D)
    else:
        shift = np.zeros(D, dtype=np.int64)

    algo_id = ALGO_ORDER.index(algo)
    t_dep = ALGO_INFO[algo]["t_dependent"]
    budgets = iters if t_dep else [max(iters)]

    data = {}
    for T in budgets:
        prob = Problem(target, shift, cfg["ssim_sigma"], cfg["ssim_truncate"])
        seed_parts = run_seed_seq(cfg, img_idx, res, pop, run) + [100 + algo_id] + ([T] if t_dep else [])
        rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
        cps = [T] if t_dep else iters
        rec = Recorder(T, cps)
        rec.prob = prob
        X = X0.copy()
        F = prob.evaluate(X)
        rec(0, X, F)
        ALGOS[algo](prob, X, F, T, rng, rec)
        assert prob.nfe == pop * (T + 1), f"{algo}: NFE {prob.nfe} != {pop*(T+1)}"
        for Tc in cps:
            data[f"hist_{Tc}"] = rec.hist[:Tc + 1].astype(np.float32)
            data[f"img_{Tc}"] = prob.decode_img(rec.snap[Tc]).astype(np.float32)
            data[f"time_{Tc}"] = np.float64(rec.snap_time[Tc])
            data[f"nfe_{Tc}"] = np.int64(pop * (Tc + 1))
    data["meta"] = np.array(json.dumps(dict(img_key=img_key, res=res, pop=pop, algo=algo, run=run,
                                            encoding=cfg["encoding"])))
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, out_path)
    return out_path


def job_cost(cfg, job):
    iters = cfg["iters"]
    T_tot = sum(iters) if ALGO_INFO[job["algo"]]["t_dependent"] else max(iters)
    return job["pop"] * T_tot * COST_PER_EVAL.get(job["res"], (job["res"] / 16.0) ** 2)


def build_jobs(cfg, images, raw_dir):
    jobs = []
    for img_idx, (img_key, path, _lbl) in enumerate(images):
        for res in cfg["resolutions"]:
            for pop in cfg["pops"]:
                for algo in ALGO_ORDER:
                    for run in range(cfg["runs"]):
                        out = os.path.join(raw_dir, job_filename(img_key, res, pop, algo, run))
                        jobs.append(dict(cfg=cfg, img_idx=img_idx, img_key=img_key, path=path,
                                         res=res, pop=pop, algo=algo, run=run, out_path=out))
    return jobs


def is_valid_npz(path, cfg, algo):
    try:
        with np.load(path) as z:
            iters = cfg["iters"]
            need = [f"hist_{T}" for T in iters] + [f"img_{T}" for T in iters]
            return all(k in z.files for k in need)
    except Exception:
        return False


def calibrate(cfg, log):
    """Bu makinedeki değerlendirme hızını ölçer (ETA için)."""
    log("Kalibrasyon: SSIM değerlendirme hızı ölçülüyor...")
    out = {}
    for res in cfg["resolutions"]:
        rng = np.random.default_rng(0)
        tgt = rng.choice(PALETTE, size=(res, res))
        prob = Problem(tgt, np.zeros(res * res, dtype=np.int64))
        X = rng.random((max(cfg["pops"]), res * res))
        prob.evaluate(X)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            prob.evaluate(X)
            n += X.shape[0]
        us = (time.perf_counter() - t0) / n * 1e6
        out[res] = us
        log(f"  {res}×{res}: {us:.1f} µs / değerlendirme (tek çekirdek)")
    return out


def estimate_total(cfg, jobs, calib, workers):
    tot = 0.0
    for j in jobs:
        iters = cfg["iters"]
        T_tot = sum(iters) if ALGO_INFO[j["algo"]]["t_dependent"] else max(iters)
        tot += j["pop"] * (T_tot + 1) * calib[j["res"]] * 1e-6 * 1.25   # %25 algoritma ek yükü
    return tot / max(1, workers)


# =============================================================================
# 7. ÇALIŞTIRMA (RUN) KOMUTU
# =============================================================================

def resolve_images(args):
    paths = args.images
    if not paths:
        cands = sorted(glob.glob(os.path.join("images", "*")))
        paths = [p for p in cands if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))]
    if not paths:
        sys.exit("HATA: Görüntü bulunamadı. --images ile yolları verin veya 'images/' klasörüne koyun.")
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f"HATA: Görüntü bulunamadı: {p}")
    labels = args.labels or DEFAULT_LABELS[:len(paths)]
    if len(labels) < len(paths):
        labels += [f"Görüntü {i+1}" for i in range(len(labels), len(paths))]
    return [(f"img{i+1}", os.path.abspath(p), labels[i]) for i, p in enumerate(paths)]


def env_info():
    import scipy
    info = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), cpu_count=os.cpu_count())
    try:
        import subprocess
        if sys.platform == "darwin":
            info["cpu_brand"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return info


def cmd_run(args, cfg):
    out = args.out
    raw_dir = os.path.join(out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    log = Logger(os.path.join(out, "log.txt"))
    images = resolve_images(args)

    cfg_path = os.path.join(out, "config.json")
    stored = dict(cfg=cfg, images=[dict(key=k, path=p, label=l) for k, p, l in images])
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("cfg") != cfg and not args.force:
            sys.exit("HATA: Bu klasörde farklı ayarlarla başlatılmış bir deney var. "
                     "Farklı bir --out klasörü kullanın veya --force verin.")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(stored, f, ensure_ascii=False, indent=2)
    try:
        import shutil
        shutil.copy2(os.path.abspath(__file__), os.path.join(out, "deney_kullanilan_kod.py"))
    except Exception:
        pass

    if sys.platform == "darwin" and platform.machine() != "arm64":
        log("UYARI: Python arm64 değil (Rosetta?). Apple Silicon'da native arm64 Python kullanın, "
            "aksi halde ciddi yavaşlama olur.")

    workers = args.workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = build_jobs(cfg, images, raw_dir)
    todo = [j for j in jobs if not is_valid_npz(j["out_path"], cfg, j["algo"])]
    log(f"Toplam iş: {len(jobs)} | Tamamlanmış: {len(jobs) - len(todo)} | Kalan: {len(todo)} | "
        f"Paralel işçi: {workers}")
    for k, p, l in images:
        log(f"  {k}: {l} -> {p}")

    info_path = os.path.join(out, "run_info.json")
    info = dict(env=env_info(), started=now_str(), workers=workers)
    if not todo:
        log("Tüm işler zaten tamamlanmış.")
        return
    calib = calibrate(cfg, log)
    est = estimate_total(cfg, todo, calib, workers)
    info["calibration_us_per_eval"] = calib
    info["estimated_seconds"] = est
    log(f"TAHMİNİ SÜRE (kalan işler): ~{fmt_dur(est)}")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    todo.sort(key=lambda j: -job_cost(cfg, j))          # pahalı işler önce (yük dengeleme)
    total_cost = sum(job_cost(cfg, j) for j in todo)
    done_cost, n_done, n_fail = 0.0, 0, 0
    t0 = time.perf_counter()
    last_print = 0.0
    fail_log = os.path.join(out, "failed_jobs.txt")

    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, j): j for j in todo}
        try:
            for fut in cf.as_completed(futs):
                j = futs[fut]
                try:
                    fut.result()
                    n_done += 1
                except Exception as e:
                    n_fail += 1
                    with open(fail_log, "a", encoding="utf-8") as f:
                        f.write(f"{now_str()} {os.path.basename(j['out_path'])}: {e!r}\n"
                                f"{traceback.format_exc()}\n")
                    log(f"HATA: {os.path.basename(j['out_path'])}: {e!r}")
                done_cost += job_cost(cfg, j)
                el = time.perf_counter() - t0
                if el - last_print > 30 or n_done + n_fail == len(todo):
                    last_print = el
                    frac = done_cost / total_cost
                    eta = el / frac * (1 - frac) if frac > 0 else float("nan")
                    log(f"İlerleme: {n_done + n_fail}/{len(todo)} iş (%{100*frac:5.1f} iş yükü) | "
                        f"geçen: {fmt_dur(el)} | kalan tahmini: {fmt_dur(eta)} | hata: {n_fail}")
        except KeyboardInterrupt:
            log("Kullanıcı tarafından durduruldu. Tamamlanan işler kaydedildi; "
                "aynı komutla kaldığı yerden devam edebilirsiniz.")
            for f_ in futs:
                f_.cancel()
            raise

    info["finished"] = now_str()
    info["elapsed_seconds"] = time.perf_counter() - t0
    info["failed_jobs"] = n_fail
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    log(f"Deney tamamlandı. Süre: {fmt_dur(info['elapsed_seconds'])} | Hatalı iş: {n_fail}")
    if n_fail:
        log(f"Hatalı işler için: {fail_log}. Aynı komutu tekrar çalıştırmak yalnızca bunları yeniden dener.")


# =============================================================================
# 8. ANALİZ
# =============================================================================

def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        run_max = max(run_max, val)
        adj[i] = run_max
    return adj


def wilcoxon_paired(a, b):
    """İki algoritmanın aynı koşulardaki (eşleşik) sonuçları. p değeri; tüm farklar 0 ise 1.0."""
    from scipy.stats import wilcoxon
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0, atol=1e-12):
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
               9: 3.102, 10: 3.164}


def draw_cd_diagram(avg_ranks, cd, title, path_noext, savefig):
    import matplotlib.pyplot as plt
    names = list(avg_ranks.keys())
    ranks = np.array([avg_ranks[n] for n in names])
    k = len(names)
    order = np.argsort(ranks)
    names = [names[i] for i in order]
    ranks = ranks[order]
    # Anlamlı farkı olmayan gruplar
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] <= cd:
            j += 1
        if j > i and not any(g[0] <= i and g[1] >= j for g in groups):
            groups.append((i, j))
    half = (k + 1) // 2
    g_top = -0.35
    lab_top = g_top - 0.28 * max(1, len(groups)) - 0.25
    step = 0.42
    y_min = lab_top - step * (half - 1) - 0.4
    fig_h = 1.0 + 0.55 * (1.2 - y_min)
    fig, ax = plt.subplots(figsize=(9, fig_h))
    lo, hi = 1, k
    ax.set_xlim(lo - 1.6, hi + 1.6)
    ax.set_ylim(y_min, 1.3)
    ax.axis("off")
    ax.hlines(0, lo, hi, color="k", lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, 0, 0.12, color="k", lw=1)
        ax.text(r, 0.18, str(r), ha="center", va="bottom", fontsize=9)
    ax.plot([lo, lo + cd], [0.95, 0.95], color="k", lw=2)
    ax.vlines([lo, lo + cd], 0.88, 1.02, color="k", lw=1)
    ax.text(lo + cd / 2, 1.05, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)
    for gi, (i, j) in enumerate(groups):
        yy = g_top - gi * 0.28
        ax.plot([ranks[i] - 0.04, ranks[j] + 0.04], [yy, yy], color="k", lw=3.5, solid_capstyle="butt")
    for i, (n, r) in enumerate(zip(names, ranks)):
        if i < half:
            yy = lab_top - i * step
            ax.plot([r, r, lo - 0.25], [0, yy, yy], color="k", lw=0.8)
            ax.text(lo - 0.3, yy, f"{n} ({r:.2f})", ha="right", va="center", fontsize=9)
        else:
            yy = lab_top - (k - 1 - i) * step
            ax.plot([r, r, hi + 0.25], [0, yy, yy], color="k", lw=0.8)
            ax.text(hi + 0.3, yy, f"({r:.2f}) {n}", ha="left", va="center", fontsize=9)
    ax.set_title(title, fontsize=10, pad=6)
    savefig(fig, path_noext)
    plt.close(fig)


def cmd_analyze(args, cfg=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import friedmanchisquare, rankdata

    out = args.out
    cfg_path = os.path.join(out, "config.json")
    if not os.path.exists(cfg_path):
        sys.exit(f"HATA: {cfg_path} yok. Önce deneyi çalıştırın.")
    with open(cfg_path, encoding="utf-8") as f:
        stored = json.load(f)
    cfg = stored["cfg"]
    images = [(d["key"], d["path"], d["label"]) for d in stored["images"]]
    lbl = {k: l for k, _, l in images}
    short = {k: f"G{i+1}" for i, (k, _, _) in enumerate(images)}
    raw_dir = os.path.join(out, "raw")
    tab_dir = os.path.join(out, "tables")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    log = Logger(os.path.join(out, "log.txt"))
    log("Analiz başlıyor...")

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
                         "axes.grid": True, "grid.alpha": 0.3})

    def savefig(fig, path_noext):
        fig.savefig(path_noext + ".png", bbox_inches="tight")
        fig.savefig(path_noext + ".pdf", bbox_inches="tight")

    iters = sorted(cfg["iters"])
    Tmax = max(iters)
    algos = ALGO_ORDER
    alab = {a: ALGO_INFO[a]["label"] for a in algos}

    # ---------------- Veri yükleme ----------------
    rows, hists, snaps = [], {}, {}
    missing = 0
    for k, _, _ in images:
        for res in cfg["resolutions"]:
            for pop in cfg["pops"]:
                for a in algos:
                    for run in range(cfg["runs"]):
                        p = os.path.join(raw_dir, job_filename(k, res, pop, a, run))
                        if not os.path.exists(p):
                            missing += 1
                            continue
                        with np.load(p) as z:
                            for T in iters:
                                if f"hist_{T}" not in z.files:
                                    continue
                                h = z[f"hist_{T}"].astype(np.float64)
                                img = z[f"img_{T}"]
                                fr = tone_fractions(img)
                                final = float(h[-1])
                                row = dict(img=k, res=res, pop=pop, T=T, algo=a, run=run,
                                           final=final, time=float(z[f"time_{T}"]),
                                           nfe=int(z[f"nfe_{T}"]),
                                           pct_black=100 * fr[0], pct_gray=100 * fr[1],
                                           pct_white=100 * fr[2])
                                for thr in cfg["success_thresholds"]:
                                    hit = np.nonzero(h <= thr)[0]
                                    row[f"hit_iter_{thr}"] = int(hit[0]) if hit.size else np.nan
                                rows.append(row)
                                snaps[(k, res, pop, T, a, run)] = img
                                if T == Tmax:
                                    hists[(k, res, pop, a, run)] = h
    if not rows:
        sys.exit("HATA: Hiç sonuç dosyası bulunamadı.")
    if missing:
        log(f"UYARI: {missing} sonuç dosyası eksik; analiz mevcut verilerle yapılıyor.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(tab_dir, "tum_kosular.csv"), index=False, encoding="utf-8-sig")

    # Hedef görüntüler
    targets = {(k, res): load_target(p, res) for k, p, _ in images for res in cfg["resolutions"]}

    # ---------------- Özet istatistikler ----------------
    g = df.groupby(["img", "res", "pop", "T", "algo"])
    summ = g["final"].agg(mean="mean", std=lambda x: x.std(ddof=1), median="median",
                          best="min", worst="max", n="count").reset_index()
    for thr in cfg["success_thresholds"]:
        summ[f"basari_{thr}"] = g["final"].apply(lambda x, t=thr: 100.0 * np.mean(x <= t)).values
        summ[f"ort_iter_{thr}"] = g[f"hit_iter_{thr}"].mean().values
    summ["sure_sn"] = g["time"].mean().values
    for c in ["pct_black", "pct_gray", "pct_white"]:
        summ[c] = g[c].mean().values
    summ["algo"] = pd.Categorical(summ["algo"], algos, ordered=True)
    summ = summ.sort_values(["res", "img", "pop", "T", "algo"])
    summ.to_csv(os.path.join(tab_dir, "ozet_istatistikler.csv"), index=False, encoding="utf-8-sig")

    # ---------------- Senaryo bazında Wilcoxon (en iyiye karşı) ----------------
    scen_keys = sorted({(r.img, r.res, r.pop, r.T) for r in df.itertuples()},
                       key=lambda s: (s[1], s[0], s[2], s[3]))
    finals = {}
    for (k, res, pop, T, a), sub in df.groupby(["img", "res", "pop", "T", "algo"]):
        finals[(k, res, pop, T, a)] = sub.sort_values("run")["final"].values

    wil_rows = []
    marks = {}
    for (k, res, pop, T) in scen_keys:
        av = [a for a in algos if (k, res, pop, T, a) in finals]
        means = {a: finals[(k, res, pop, T, a)].mean() for a in av}
        best = min(av, key=lambda a: means[a])
        others = [a for a in av if a != best]
        pv = []
        for a in others:
            x, y = finals[(k, res, pop, T, a)], finals[(k, res, pop, T, best)]
            n = min(len(x), len(y))
            pv.append(wilcoxon_paired(x[:n], y[:n]))
        padj = holm(pv) if pv else []
        marks[(k, res, pop, T, best)] = "best"
        for a, p_raw, p_adj in zip(others, pv, padj):
            sig = p_adj < 0.05
            marks[(k, res, pop, T, a)] = "worse" if sig else "tie"
            wil_rows.append(dict(img=k, res=res, pop=pop, T=T, en_iyi=best, algoritma=a,
                                 p=p_raw, p_holm=p_adj,
                                 sonuc=("en iyiden anlamlı derecede kötü" if sig
                                        else "en iyiden anlamlı fark yok")))
    pd.DataFrame(wil_rows).to_csv(os.path.join(tab_dir, "wilcoxon_en_iyiye_karsi.csv"),
                                  index=False, encoding="utf-8-sig")

    # ---------------- Makale tabloları (çözünürlük başına) ----------------
    def cell(k, res, pop, T, a, style):
        s = summ[(summ.img == k) & (summ.res == res) & (summ["pop"] == pop) &
                 (summ["T"] == T) & (summ.algo == a)]
        if s.empty:
            return "—"
        m, sd = float(s["mean"].iloc[0]), float(s["std"].iloc[0])
        txt = f"{m:.3f} ± {sd:.3f}" if style != "tex" else f"{m:.3f} $\\pm$ {sd:.3f}"
        mk = marks.get((k, res, pop, T, a))
        if mk == "best":
            txt = f"**{txt}**" if style == "md" else (f"\\textbf{{{txt}}}" if style == "tex" else txt + " (en iyi)")
        elif mk == "tie":
            txt = txt + ("$^{\\approx}$" if style == "tex" else " ≈")
        return txt

    xls_sheets = {}
    for res in cfg["resolutions"]:
        md = [f"### {res}×{res} çözünürlükte final hata (1 − SSIM), ortalama ± std (n = {cfg['runs']} koşu)\n",
              "| Görüntü | Pop. | İter. | " + " | ".join(alab[a] for a in algos) + " |",
              "|" + "---|" * (3 + len(algos))]
        tex = ["\\begin{table}[htbp]\\centering\\scriptsize",
               f"\\caption{{{res}$\\times${res} çözünürlükte final hata (1$-$SSIM), ortalama $\\pm$ std}}",
               "\\begin{tabular}{lll" + "c" * len(algos) + "}\\hline",
               "Görüntü & Pop. & İter. & " + " & ".join(alab[a] for a in algos) + " \\\\\\hline"]
        csv_rows = []
        for k, _, _ in images:
            for pop in cfg["pops"]:
                for T in iters:
                    md.append(f"| {short[k]} | {pop} | {T} | " +
                              " | ".join(cell(k, res, pop, T, a, "md") for a in algos) + " |")
                    tex.append(f"{short[k]} & {pop} & {T} & " +
                               " & ".join(cell(k, res, pop, T, a, "tex") for a in algos) + " \\\\")
                    r = dict(Goruntu=short[k], Pop=pop, Iter=T)
                    for a in algos:
                        r[alab[a]] = cell(k, res, pop, T, a, "csv")
                    csv_rows.append(r)
            tex.append("\\hline")
        tex += ["\\end{tabular}",
                "\\\\[2pt]\\footnotesize Kalın: en düşük ortalama. $^{\\approx}$: en iyiden anlamlı farkı yok "
                "(Wilcoxon işaretli sıra, Holm düzeltmeli, $\\alpha=0.05$).",
                "\\end{table}"]
        md.append("\n**Kalın:** en düşük ortalama hata. **≈:** en iyiden istatistiksel olarak anlamlı farkı yok "
                  "(eşleşik Wilcoxon işaretli sıra testi, Holm düzeltmesi, α = 0.05). "
                  + " ".join(f"{short[k]}: {lbl[k]}." for k, _, _ in images))
        with open(os.path.join(tab_dir, f"tablo_final_hata_{res}x{res}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
        with open(os.path.join(tab_dir, f"tablo_final_hata_{res}x{res}.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(tex) + "\n")
        dfr = pd.DataFrame(csv_rows)
        dfr.to_csv(os.path.join(tab_dir, f"tablo_final_hata_{res}x{res}.csv"), index=False, encoding="utf-8-sig")
        xls_sheets[f"Final_{res}x{res}"] = dfr

    # ---------------- Friedman + Nemenyi ----------------
    fr_lines = ["# Friedman testi ve ortalama sıralar\n",
                "Bloklar: senaryolar (görüntü × çözünürlük × popülasyon × iterasyon); "
                "değer: senaryodaki ortalama final hata. Sıra 1 = en iyi.\n"]
    fr_rows = []

    def friedman_block(mask_fn, name, fname):
        blocks = []
        for (k, res, pop, T) in scen_keys:
            if not mask_fn(k, res, pop, T):
                continue
            if all((k, res, pop, T, a) in finals for a in algos):
                blocks.append([finals[(k, res, pop, T, a)].mean() for a in algos])
        if len(blocks) < 2:
            return
        B = np.array(blocks)
        ranks = np.vstack([rankdata(b) for b in B])
        avg = ranks.mean(axis=0)
        try:
            stat, p = friedmanchisquare(*B.T)
        except Exception:
            stat, p = np.nan, np.nan
        kk, nn = len(algos), B.shape[0]
        q = NEMENYI_Q05.get(kk, 3.031)
        cd = q * math.sqrt(kk * (kk + 1) / (6.0 * nn))
        fr_lines.append(f"\n## {name} (blok sayısı = {nn})\n")
        fr_lines.append(f"Friedman χ² = {stat:.3f}, p = {p:.3e}; Nemenyi CD (α=0.05) = {cd:.3f}\n")
        fr_lines.append("| Algoritma | Ortalama sıra |\n|---|---|")
        for a, r in sorted(zip(algos, avg), key=lambda x: x[1]):
            fr_lines.append(f"| {alab[a]} | {r:.3f} |")
            fr_rows.append(dict(kapsam=name, algoritma=alab[a], ortalama_sira=r,
                                friedman_chi2=stat, p=p, nemenyi_cd=cd, blok=nn))
        draw_cd_diagram({alab[a]: r for a, r in zip(algos, avg)}, cd,
                        f"Kritik fark diyagramı — {name} (Friedman p = {p:.2e})",
                        os.path.join(fig_dir, fname), savefig)

    friedman_block(lambda *s: True, "Tüm senaryolar", "cd_diagram_tumu")
    for res in cfg["resolutions"]:
        friedman_block(lambda k, r, p_, T, res=res: r == res, f"{res}×{res}", f"cd_diagram_{res}x{res}")
    friedman_block(lambda k, r, p_, T: T == Tmax, f"Yalnızca T = {Tmax}", f"cd_diagram_T{Tmax}")
    with open(os.path.join(tab_dir, "friedman_nemenyi.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(fr_lines) + "\n")
    pd.DataFrame(fr_rows).to_csv(os.path.join(tab_dir, "friedman_nemenyi.csv"), index=False, encoding="utf-8-sig")
    xls_sheets["Friedman"] = pd.DataFrame(fr_rows)

    # ---------------- İkili Wilcoxon kazanma/beraberlik/kaybetme matrisi ----------------
    wtl = {(a, b): [0, 0, 0] for a in algos for b in algos}
    for (k, res, pop, T) in scen_keys:
        for i, a in enumerate(algos):
            for b in algos[i + 1:]:
                if (k, res, pop, T, a) not in finals or (k, res, pop, T, b) not in finals:
                    continue
                x, y = finals[(k, res, pop, T, a)], finals[(k, res, pop, T, b)]
                n = min(len(x), len(y))
                p = wilcoxon_paired(x[:n], y[:n])
                if p < 0.05 and np.median(x[:n] - y[:n]) < 0:
                    wtl[(a, b)][0] += 1; wtl[(b, a)][2] += 1
                elif p < 0.05 and np.median(x[:n] - y[:n]) > 0:
                    wtl[(a, b)][2] += 1; wtl[(b, a)][0] += 1
                else:
                    wtl[(a, b)][1] += 1; wtl[(b, a)][1] += 1
    mat = pd.DataFrame([[("—" if a == b else "{}/{}/{}".format(*wtl[(a, b)])) for b in algos] for a in algos],
                       index=[alab[a] for a in algos], columns=[alab[a] for a in algos])
    mat.to_csv(os.path.join(tab_dir, "wilcoxon_kazan_berabere_kaybet.csv"), encoding="utf-8-sig")
    with open(os.path.join(tab_dir, "wilcoxon_kazan_berabere_kaybet.md"), "w", encoding="utf-8") as f:
        f.write("# İkili karşılaştırma: kazanma / beraberlik / kaybetme sayıları\n\n"
                "Satırdaki algoritmanın sütundaki algoritmaya karşı, tüm senaryolardaki eşleşik Wilcoxon "
                "işaretli sıra testi (α = 0.05) sonuçları.\n\n")
        f.write("| | " + " | ".join(mat.columns) + " |\n|" + "---|" * (len(algos) + 1) + "\n")
        for idx, r in mat.iterrows():
            f.write(f"| **{idx}** | " + " | ".join(r.values) + " |\n")
    xls_sheets["Wilcoxon_WTL"] = mat.reset_index().rename(columns={"index": "Algoritma"})

    # ---------------- Ton dağılımı ----------------
    tone_rows = []
    for k, _, _ in images:
        for res in cfg["resolutions"]:
            fr = tone_fractions(targets[(k, res)])
            tone_rows.append(dict(Goruntu=short[k], Cozunurluk=res, Kaynak="HEDEF",
                                  Siyah=100 * fr[0], Gri=100 * fr[1], Beyaz=100 * fr[2]))
            for a in algos:
                s = summ[(summ.img == k) & (summ.res == res) & (summ["pop"] == max(cfg["pops"])) &
                         (summ["T"] == Tmax) & (summ.algo == a)]
                if s.empty:
                    continue
                tone_rows.append(dict(Goruntu=short[k], Cozunurluk=res, Kaynak=alab[a],
                                      Siyah=float(s.pct_black.iloc[0]), Gri=float(s.pct_gray.iloc[0]),
                                      Beyaz=float(s.pct_white.iloc[0])))
    tone_df = pd.DataFrame(tone_rows)
    tone_df.to_csv(os.path.join(tab_dir, "ton_dagilimi.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(tab_dir, "ton_dagilimi.md"), "w", encoding="utf-8") as f:
        f.write(f"# Ton dağılımı (%) — hedef ve üretilen görüntüler (Pop = {max(cfg['pops'])}, T = {Tmax}, "
                f"{cfg['runs']} koşu ortalaması)\n\n| Görüntü | Çöz. | Kaynak | Siyah | Gri | Beyaz |\n"
                "|---|---|---|---|---|---|\n")
        for r in tone_rows:
            f.write(f"| {r['Goruntu']} | {r['Cozunurluk']} | {r['Kaynak']} | {r['Siyah']:.1f} | "
                    f"{r['Gri']:.1f} | {r['Beyaz']:.1f} |\n")
    xls_sheets["Ton_dagilimi"] = tone_df

    # ---------------- Süre, başarı oranı, yakınsama hızı ----------------
    perf = summ[(summ["T"] == Tmax)].copy()
    perf_rows = []
    for res in cfg["resolutions"]:
        for pop in cfg["pops"]:
            for a in algos:
                s = perf[(perf.res == res) & (perf["pop"] == pop) & (perf.algo == a)]
                if s.empty:
                    continue
                r = dict(Cozunurluk=res, Pop=pop, Algoritma=alab[a],
                         Ort_sure_sn=float(s.sure_sn.mean()))
                for thr in cfg["success_thresholds"]:
                    r[f"Basari_%_(hata<={thr})"] = float(s[f"basari_{thr}"].mean())
                    r[f"Ort_iter_(hata<={thr})"] = float(np.nanmean(s[f"ort_iter_{thr}"])) \
                        if np.isfinite(s[f"ort_iter_{thr}"]).any() else np.nan
                perf_rows.append(r)
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(os.path.join(tab_dir, "sure_basari_yakinsama.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(tab_dir, "sure_basari_yakinsama.md"), "w", encoding="utf-8") as f:
        f.write(f"# Çalışma süresi, başarı oranı ve yakınsama hızı (T = {Tmax}, görüntüler üzerinden ortalama)\n\n"
                "Süre: tek koşu, saniye (paralel çalıştırmada ölçüldüğü için göreli karşılaştırma içindir). "
                "Başarı: final hatanın eşik altında kaldığı koşu yüzdesi. Ort. iter.: eşiğe ilk ulaşılan "
                "iterasyonun ortalaması (yalnızca ulaşan koşular).\n\n")
        f.write("| " + " | ".join(perf_df.columns) + " |\n|" + "---|" * len(perf_df.columns) + "\n")
        for _, r in perf_df.iterrows():
            f.write("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values) + " |\n")
    xls_sheets["Sure_basari"] = perf_df

    # ---------------- Parametre ve ayar tabloları ----------------
    with open(os.path.join(tab_dir, "algoritma_parametreleri.md"), "w", encoding="utf-8") as f:
        f.write("# Algoritma parametreleri\n\n| Algoritma | Kaynak | Parametreler |\n|---|---|---|\n")
        for a in algos:
            f.write(f"| {alab[a]} | {ALGO_INFO[a]['ref']} | {ALGO_INFO[a]['params']} |\n")
        f.write("\n# Ortak deney koşulları\n\n| Ayar | Değer |\n|---|---|\n")
        for kk, vv in COMMON_SETTINGS:
            f.write(f"| {kk} | {vv} |\n")
        f.write(f"| Çözünürlükler | {', '.join(f'{r}×{r}' for r in cfg['resolutions'])} |\n"
                f"| Popülasyon | {', '.join(map(str, cfg['pops']))} |\n"
                f"| İterasyon | {', '.join(map(str, iters))} |\n"
                f"| Bağımsız koşu | {cfg['runs']} |\n"
                f"| Kodlama | {cfg['encoding']} |\n"
                f"| Ana tohum (seed) | {cfg['master_seed']} |\n")
    xls_sheets["Parametreler"] = pd.DataFrame(
        [dict(Algoritma=alab[a], Kaynak=ALGO_INFO[a]["ref"], Parametreler=ALGO_INFO[a]["params"]) for a in algos])
    xls_sheets["Ozet_tum"] = summ

    try:
        with pd.ExcelWriter(os.path.join(tab_dir, "tum_tablolar.xlsx")) as xw:
            for name, d in xls_sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    except Exception as e:
        log(f"Not: Excel dosyası yazılamadı ({e!r}); CSV/MD/TEX dosyaları mevcut.")

    # ---------------- ŞEKİLLER ----------------
    colors = dict(zip(algos, plt.cm.tab10(np.linspace(0, 1, 10))[:len(algos)]))
    styles = {a: ("--" if a in ("DE-H", "EA") else "-") for a in algos}

    # Şekil: ön işleme
    fig, axes = plt.subplots(len(images), 1 + len(cfg["resolutions"]),
                             figsize=(2.2 * (1 + len(cfg["resolutions"])), 2.3 * len(images)), squeeze=False)
    for i, (k, p, l) in enumerate(images):
        axes[i, 0].imshow(np.asarray(load_gray(p)), cmap="gray", vmin=0, vmax=255)
        axes[i, 0].set_title(f"{short[k]}: gri ton", fontsize=8)
        for j, res in enumerate(cfg["resolutions"]):
            axes[i, j + 1].imshow(targets[(k, res)], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            fr = tone_fractions(targets[(k, res)])
            axes[i, j + 1].set_title(f"{res}×{res} (S/G/B: {100*fr[0]:.0f}/{100*fr[1]:.0f}/{100*fr[2]:.0f}%)",
                                     fontsize=7)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle("Test görüntüleri ve 3 tonlu hedefler", fontsize=10)
    savefig(fig, os.path.join(fig_dir, "on_isleme_hedefler"))
    plt.close(fig)

    # Şekil: yakınsama eğrileri (T = Tmax), görüntü × çözünürlük ızgarası, her popülasyon için
    for pop in cfg["pops"]:
        fig, axes = plt.subplots(len(images), len(cfg["resolutions"]),
                                 figsize=(4.2 * len(cfg["resolutions"]), 3.0 * len(images)), squeeze=False)
        for i, (k, _, _) in enumerate(images):
            for j, res in enumerate(cfg["resolutions"]):
                ax = axes[i, j]
                for a in algos:
                    H = [hists[(k, res, pop, a, r)] for r in range(cfg["runs"]) if (k, res, pop, a, r) in hists]
                    if not H:
                        continue
                    H = np.vstack(H)
                    m, s = H.mean(0), H.std(0, ddof=1) if H.shape[0] > 1 else np.zeros(H.shape[1])
                    x = np.arange(H.shape[1])
                    ax.plot(x, m, styles[a], color=colors[a], lw=1.2, label=alab[a])
                    ax.fill_between(x, np.clip(m - s, 0, None), m + s, color=colors[a], alpha=0.12, lw=0)
                ax.set_title(f"{short[k]} — {res}×{res}", fontsize=9)
                ax.set_xlabel("İterasyon")
                ax.set_ylabel("1 − SSIM")
                ax.set_ylim(bottom=0)
        h_, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=len(algos), frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(f"Yakınsama eğrileri (ortalama ± std, {cfg['runs']} koşu, Pop = {pop}, T = {Tmax})",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        savefig(fig, os.path.join(fig_dir, f"yakinsama_izgara_p{pop}"))
        plt.close(fig)
        # Ayrı ayrı (makaleye tek tek eklemek için)
        for i, (k, _, _) in enumerate(images):
            for res in cfg["resolutions"]:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                for a in algos:
                    H = [hists[(k, res, pop, a, r)] for r in range(cfg["runs"]) if (k, res, pop, a, r) in hists]
                    if not H:
                        continue
                    H = np.vstack(H)
                    m = H.mean(0)
                    s = H.std(0, ddof=1) if H.shape[0] > 1 else np.zeros_like(m)
                    x = np.arange(H.shape[1])
                    ax.plot(x, m, styles[a], color=colors[a], lw=1.3, label=alab[a])
                    ax.fill_between(x, np.clip(m - s, 0, None), m + s, color=colors[a], alpha=0.12, lw=0)
                ax.set_xlabel("İterasyon")
                ax.set_ylabel("1 − SSIM")
                ax.set_ylim(bottom=0)
                ax.set_title(f"{lbl[k]} — {res}×{res}, Pop = {pop}", fontsize=9)
                ax.legend(fontsize=7, ncol=2)
                savefig(fig, os.path.join(fig_dir, f"yakinsama_{k}_r{res}_p{pop}"))
                plt.close(fig)

    # Şekil: kutu grafikleri (T = Tmax)
    for pop in cfg["pops"]:
        fig, axes = plt.subplots(len(images), len(cfg["resolutions"]),
                                 figsize=(4.2 * len(cfg["resolutions"]), 2.9 * len(images)), squeeze=False)
        for i, (k, _, _) in enumerate(images):
            for j, res in enumerate(cfg["resolutions"]):
                ax = axes[i, j]
                data = [finals.get((k, res, pop, Tmax, a), np.array([np.nan])) for a in algos]
                bp = ax.boxplot(data, patch_artist=True, widths=0.6)
                ax.set_xticks(range(1, len(algos) + 1))
                ax.set_xticklabels([alab[a] for a in algos], rotation=45, fontsize=7)
                for patch, a in zip(bp["boxes"], algos):
                    patch.set_facecolor(colors[a]); patch.set_alpha(0.5)
                ax.set_title(f"{short[k]} — {res}×{res}", fontsize=9)
                ax.set_ylabel("Final 1 − SSIM")
        fig.suptitle(f"Final hata dağılımları ({cfg['runs']} koşu, Pop = {pop}, T = {Tmax})", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        savefig(fig, os.path.join(fig_dir, f"kutu_grafigi_p{pop}"))
        plt.close(fig)

    # Şekil: üretilen görüntü ızgaraları (medyan koşu)
    combos = [(T, pop) for T in iters for pop in cfg["pops"]]
    for k, _, _ in images:
        for res in cfg["resolutions"]:
            fig, axes = plt.subplots(len(combos), 1 + len(algos),
                                     figsize=(1.25 * (1 + len(algos)), 1.35 * len(combos)), squeeze=False)
            for r_i, (T, pop) in enumerate(combos):
                axes[r_i, 0].imshow(targets[(k, res)], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                axes[r_i, 0].set_ylabel(f"{T}i\n{pop}p", fontsize=7, rotation=0, labelpad=16, va="center")
                if r_i == 0:
                    axes[r_i, 0].set_title("Hedef", fontsize=8)
                for c_i, a in enumerate(algos):
                    ax = axes[r_i, c_i + 1]
                    if (k, res, pop, T, a) in finals:
                        v = finals[(k, res, pop, T, a)]
                        med_run = int(np.argsort(v)[len(v) // 2])
                        img = snaps.get((k, res, pop, T, a, med_run))
                        if img is not None:
                            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                            ax.text(0.5, -0.08, f"{v[med_run]:.3f}", transform=ax.transAxes,
                                    ha="center", va="top", fontsize=6)
                    if r_i == 0:
                        ax.set_title(alab[a], fontsize=8)
                for ax in axes[r_i]:
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
            fig.suptitle(f"{lbl[k]} — {res}×{res}: medyan koşunun ürettiği görüntüler (altta 1 − SSIM)",
                         fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            savefig(fig, os.path.join(fig_dir, f"goruntu_izgara_{k}_r{res}"))
            plt.close(fig)

    # Şekil: ortalama hata ısı haritası (T = Tmax)
    for pop in cfg["pops"]:
        rowsl, M = [], []
        for res in cfg["resolutions"]:
            for k, _, _ in images:
                rowsl.append(f"{short[k]} {res}×{res}")
                M.append([finals[(k, res, pop, Tmax, a)].mean() if (k, res, pop, Tmax, a) in finals else np.nan
                          for a in algos])
        M = np.array(M)
        fig, ax = plt.subplots(figsize=(1.0 * len(algos) + 2, 0.45 * len(rowsl) + 1.2))
        im = ax.imshow(M, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(algos))); ax.set_xticklabels([alab[a] for a in algos], rotation=45)
        ax.set_yticks(range(len(rowsl))); ax.set_yticklabels(rowsl)
        ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6,
                            color="w" if M[i, j] > np.nanmean(M) else "k")
        fig.colorbar(im, ax=ax, label="Ortalama 1 − SSIM")
        ax.set_title(f"Ortalama final hata (Pop = {pop}, T = {Tmax})", fontsize=10)
        savefig(fig, os.path.join(fig_dir, f"isi_haritasi_p{pop}"))
        plt.close(fig)

    # ---------------- Rapor ----------------
    info = {}
    ip = os.path.join(out, "run_info.json")
    if os.path.exists(ip):
        with open(ip, encoding="utf-8") as f:
            info = json.load(f)
    best_count = {a: 0 for a in algos}
    for kk, v in marks.items():
        if v == "best":
            best_count[kk[-1]] += 1
    rep = ["# Deney raporu\n",
           f"Oluşturulma: {now_str()}\n",
           "## Deney düzeni\n",
           f"- Görüntüler: " + "; ".join(f"{short[k]} = {lbl[k]}" for k, _, _ in images),
           f"- Çözünürlük: {cfg['resolutions']}, Popülasyon: {cfg['pops']}, İterasyon: {iters}, "
           f"Koşu: {cfg['runs']}, Kodlama: {cfg['encoding']}",
           f"- Toplam koşu kaydı: {len(df)} (eksik dosya: {missing})",
           f"- Ortam: {json.dumps(info.get('env', {}), ensure_ascii=False)}",
           f"- Deney süresi: {fmt_dur(info.get('elapsed_seconds', 0))} (işçi sayısı: {info.get('workers', '?')})\n",
           "## Senaryo birincilikleri (en düşük ortalama hata)\n",
           "| Algoritma | Birinci olduğu senaryo sayısı |", "|---|---|"]
    rep += [f"| {alab[a]} | {best_count[a]} / {len(scen_keys)} |" for a in algos]
    rep += ["\n## Friedman / Nemenyi\n", "Bkz. `tables/friedman_nemenyi.md` ve `figures/cd_diagram_*.png`.\n",
            "## Dosyalar\n",
            "- `tables/tablo_final_hata_*.md|.tex|.csv` — makale tabloları (ortalama ± std, en iyi kalın, ≈ işaretli)",
            "- `tables/ozet_istatistikler.csv` — tüm senaryolar için ortalama, std, medyan, en iyi, en kötü, "
            "başarı oranı, süre, ton dağılımı",
            "- `tables/wilcoxon_*.csv|.md` — istatistiksel testler",
            "- `tables/ton_dagilimi.*`, `tables/sure_basari_yakinsama.*`, `tables/algoritma_parametreleri.md`",
            "- `tables/tum_tablolar.xlsx` — tüm tablolar tek Excel dosyasında",
            "- `figures/` — yakınsama eğrileri, kutu grafikleri, görüntü ızgaraları, CD diyagramları, "
            "ısı haritaları, ön işleme şekli (PNG 300 dpi + PDF)",
            "- `raw/` — her koşunun ham verisi (geçmiş eğrisi, en iyi görüntü, süre)"]
    with open(os.path.join(out, "RAPOR.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    log(f"Analiz tamamlandı. Çıktılar: {os.path.abspath(out)}  (özet: RAPOR.md)")


# =============================================================================
# 9. SELFTEST
# =============================================================================

def cmd_selftest(args):
    log = Logger()
    ok = True
    # (a) SSIM doğrulaması
    try:
        from skimage.metrics import structural_similarity as sk_ssim
        rng = np.random.default_rng(1)
        for res in (16, 32, 64):
            t = rng.choice(PALETTE, size=(res, res))
            Y = rng.choice(PALETTE, size=(20, res, res))
            ours = SSIMBatch(t)(Y)
            ref = np.array([sk_ssim(t, y, data_range=1.0, gaussian_weights=True, sigma=1.2,
                                    use_sample_covariance=False) for y in Y])
            d = float(np.abs(ours - ref).max())
            log(f"SSIM {res}×{res}: skimage ile maksimum fark = {d:.2e}")
            ok &= d < 1e-10
    except ImportError:
        log("Not: scikit-image kurulu değil; SSIM karşılaştırması atlandı (pip install scikit-image).")
    # (b) Algoritmalar: NFE, monotonluk, tekrarlanabilirlik, öğrenme
    rng = np.random.default_rng(2)
    res = 16
    tgt = rng.choice(PALETTE, size=(res, res))
    D, N, T = res * res, 20, 60
    for a in ALGO_ORDER:
        hs = []
        for rep in range(2):
            prob = Problem(tgt, np.random.default_rng(3).integers(0, 3, D))
            r = np.random.default_rng(np.random.SeedSequence([7, ALGO_ORDER.index(a)]))
            X0 = np.random.default_rng(5).random((N, D))
            rec = Recorder(T, [T]); rec.prob = prob
            F = prob.evaluate(X0); rec(0, X0, F)
            ALGOS[a](prob, X0.copy(), F, T, r, rec)
            hs.append(rec.hist.copy())
            nfe_ok = prob.nfe == N * (T + 1)
        mono = bool(np.all(np.diff(hs[0]) <= 1e-15))
        det = bool(np.array_equal(hs[0], hs[1]))
        learn = hs[0][-1] < hs[0][0]
        status = "OK" if (nfe_ok and mono and det and learn) else "SORUN"
        ok &= status == "OK"
        log(f"{a:5s}: NFE={'ok' if nfe_ok else 'HATA'} monoton={mono} tekrarlanabilir={det} "
            f"iyileşme={hs[0][0]:.3f}→{hs[0][-1]:.3f}  [{status}]")
    # (c) T'den bağımsız algoritmalarda önek eşdeğerliği
    for a in [x for x in ALGO_ORDER if not ALGO_INFO[x]["t_dependent"]]:
        hh = []
        for T_ in (30, 60):
            prob = Problem(tgt, np.zeros(D, dtype=np.int64))
            r = np.random.default_rng(11)
            X0 = np.random.default_rng(5).random((N, D))
            rec = Recorder(T_, [T_]); rec.prob = prob
            F = prob.evaluate(X0); rec(0, X0, F)
            ALGOS[a](prob, X0.copy(), F, T_, r, rec)
            hh.append(rec.hist)
        eq = np.array_equal(hh[0], hh[1][:31])
        ok &= eq
        log(f"{a:5s}: kısa bütçe = uzun koşunun öneki → {eq}")
    log("SELFTEST " + ("BAŞARILI" if ok else "BAŞARISIZ — lütfen çıktıyı kontrol edin"))
    return ok


# =============================================================================
# 10. ANA GİRİŞ
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Görüntü yeniden üretme — metasezgisel karşılaştırma deneyi")
    ap.add_argument("command", choices=["selftest", "quick", "run", "analyze", "all"])
    ap.add_argument("--images", nargs="*", help="Hedef görüntü dosyaları (sırasıyla Görüntü 1, 2, 3)")
    ap.add_argument("--labels", nargs="*", help="Görüntü etiketleri (isteğe bağlı)")
    ap.add_argument("--out", default=None, help="Çıktı klasörü (varsayılan: sonuclar / sonuclar_quick)")
    ap.add_argument("--workers", type=int, default=None, help="Paralel işçi sayısı (varsayılan: çekirdek−2)")
    ap.add_argument("--runs", type=int, default=None, help="Koşu sayısı (varsayılan 30)")
    ap.add_argument("--encoding", choices=["shifted", "ordinal"], default=None)
    ap.add_argument("--force", action="store_true", help="Farklı ayarlı mevcut klasörün üzerine devam et")
    args = ap.parse_args()

    if args.command == "selftest":
        sys.exit(0 if cmd_selftest(args) else 1)

    cfg = dict(QUICK_CONFIG if args.command == "quick" else FULL_CONFIG)
    if args.runs:
        cfg["runs"] = args.runs
    if args.encoding:
        cfg["encoding"] = args.encoding
    if args.out is None:
        args.out = "sonuclar_quick" if args.command == "quick" else "sonuclar"

    if args.command in ("quick", "run", "all"):
        cmd_run(args, cfg)
    if args.command in ("quick", "analyze", "all"):
        cmd_analyze(args)


if __name__ == "__main__":
    mp.freeze_support()
    main()
