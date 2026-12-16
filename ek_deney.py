#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ek deneyler ve ek analizler
=============================================

Bu betik, ana deneyin kodunu (deney.py) DEĞİŞTİRMEDEN kullanır ve
ek deneyleri ile ek analizleri üretir.

Ek deney grupları (hepsi: 16x16 ve 32x32, Pop = 50/100, T = 500/1000/5000, 30 çalıştırma)
  kodlama : Görüntü 1-3, 3 ton, SABİT (sıralı) ton kodlaması
  gercek  : camera ve cell (scikit-image, CC0), 3 ton, rastgele kodlama
  palet5  : Görüntü 1, camera, cell, 5 ton, rastgele kodlama
  tani    : Görüntü 1-3, 3 ton, rastgele kodlama, Pop = 100, T = 5000;
            ana deneyin birebir tekrarı + popülasyon çeşitliliği ve
            değişen piksel kayıtları

Komutlar
  python ek_deney.py selftest  --ana sonuclar      # doğrulama (~2 dk)
  python ek_deney.py quick                         # küçük ölçekli uçtan uca deneme (~3 dk)
  python ek_deney.py zaman                         # seri (tek çekirdek) süre ölçümü (~10 dk)
  python ek_deney.py run                           # ek deneyler (kaldığı yerden devam eder)
  python ek_deney.py analyze   --ana sonuclar      # tüm ek çizelgeler ve şekiller
  python ek_deney.py all       --ana sonuclar      # selftest + zaman + run + analyze
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import math
import time
import argparse
import platform
import traceback
import datetime
import concurrent.futures as cf
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import deney as base  # noqa: E402  (ana deneyin değiştirilmemiş kodu)

ALGO_ORDER = base.ALGO_ORDER
ALGO_INFO = base.ALGO_INFO
ALGOS = base.ALGOS
LABEL = {a: ALGO_INFO[a]["label"] for a in ALGO_ORDER}

MASTER_SEED = 20261022          # ana deneyle aynı
SSIM_SIGMA, SSIM_TRUNC = 1.2, 3.5

# Görüntü anahtarı -> (tohum indeksi, etiket). İlk üçü ana deneyle aynı indeksleri kullanır.
IMAGES = {
    "img1":   (0, "Görüntü 1"),
    "img2":   (1, "Görüntü 2"),
    "img3":   (2, "Görüntü 3"),
    "camera": (3, "camera"),
    "cell":   (4, "cell"),
}

FULL = dict(resolutions=[16, 32], pops=[50, 100], iters=[500, 1000, 5000], runs=30)
SUITES = {
    "kodlama": dict(FULL, images=["img1", "img2", "img3"], K=3, encoding="ordinal", diag=False),
    "gercek":  dict(FULL, images=["camera", "cell"], K=3, encoding="shifted", diag=False),
    "palet5":  dict(FULL, images=["img1", "camera", "cell"], K=5, encoding="shifted", diag=False),
    "tani":    dict(resolutions=[16, 32], pops=[100], iters=[5000], runs=30,
                    images=["img1", "img2", "img3"], K=3, encoding="shifted", diag=True),
}
QUICK = {
    "kodlama": dict(SUITES["kodlama"], resolutions=[16], pops=[20], iters=[50, 100], runs=3),
    "gercek":  dict(SUITES["gercek"], resolutions=[16], pops=[20], iters=[50, 100], runs=3),
    "palet5":  dict(SUITES["palet5"], resolutions=[16], pops=[20], iters=[50, 100], runs=3),
    "tani":    dict(SUITES["tani"], resolutions=[16], pops=[20], iters=[100], runs=3),
}
COST = {16: 1.0, 32: 3.5, 64: 14.0}


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(s):
    s = int(max(0, s)); h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h} sa {m:02d} dk" if h else f"{m} dk {s:02d} sn"


class Log:
    def __init__(self, path=None):
        self.path = path

    def __call__(self, *a):
        line = f"[{now()}] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# =============================================================================
# Görüntüler ve problem
# =============================================================================

def load_source(key, images_dir=None):
    from PIL import Image
    if key in ("img1", "img2", "img3"):
        d = images_dir or os.path.join(HERE, "images")
        return Image.open(os.path.join(d, f"goruntu{key[-1]}.png")).convert("L")
    import skimage.data as skd
    arr = {"camera": skd.camera, "cell": skd.cell}[key]()
    return Image.fromarray(arr).convert("L")


def palette(K):
    return np.linspace(0.0, 1.0, K)


_TCACHE = {}


def load_target(key, res, K, images_dir=None):
    """Gri ton -> ortadan kare kırpma -> res x res (bicubic) -> en yakın K tona yuvarlama.
    Kare görüntülerde (Görüntü 1-3, camera) kırpma etkisizdir; ana deneyle birebir aynıdır."""
    ck = (key, res, K, images_dir)
    if ck not in _TCACHE:
        g = load_source(key, images_dir)
        m = min(g.size)
        g = g.crop(((g.width - m) // 2, (g.height - m) // 2, (g.width + m) // 2, (g.height + m) // 2))
        a = np.asarray(g.resize((res, res), base.resample_bicubic()), dtype=np.float64) / 255.0
        P = palette(K)
        _TCACHE[ck] = P[np.argmin(np.abs(a[..., None] - P[None, None, :]), axis=-1)]
    return _TCACHE[ck]


class ProblemK(base.Problem):
    """deney.Problem'in K tonlu genellemesi. K = 3 için ana deneyle birebir aynı sonucu verir."""

    def __init__(self, target, shift, K):
        self.K = int(K)
        self.P = palette(self.K)
        self.target = np.asarray(target, dtype=np.float64)
        self.H, self.W = self.target.shape
        self.D = self.H * self.W
        self.ssim = base.SSIMBatch(self.target, SSIM_SIGMA, SSIM_TRUNC)
        self.shift = np.asarray(shift, dtype=np.int64).ravel()
        self.nfe = 0
        self.last_idx = None

    def decode_idx(self, X):
        X = np.atleast_2d(X)
        k = np.clip((X * self.K).astype(np.int64), 0, self.K - 1)
        return (k + self.shift[None, :]) % self.K

    def decode(self, X):
        return self.P[self.decode_idx(X)]

    def evaluate(self, X):
        X = np.atleast_2d(X)
        self.nfe += X.shape[0]
        idx = self.decode_idx(X)
        self.last_idx = idx
        return 1.0 - self.ssim(self.P[idx].reshape(-1, self.H, self.W))


class DiagRecorder(base.Recorder):
    """Ana Recorder + iterasyon bazında:
       div  : aday popülasyon çeşitliliği = piksel başına, en sık tondan farklı tonda olan
              adayların oranının ortalaması (0: tüm adaylar aynı, üst sınır 1 - 1/K)
       dist : adayların o anki en iyi çözümden farklı olan piksellerinin oranı (ortalama)
       chg  : en iyi çözümde o iterasyonda değişen piksel sayısı"""

    def __init__(self, T, cps, prob, diag):
        super().__init__(T, cps)
        self.prob = prob
        self.diag = diag
        if diag:
            self.div = np.full(T + 1, np.nan, np.float32)
            self.dist = np.full(T + 1, np.nan, np.float32)
            self.chg = np.zeros(T + 1, np.float32)
            self.best_idx = None

    def __call__(self, t, X, F):
        prev = self.best_f
        super().__call__(t, X, F)
        if not self.diag:
            return
        idx = self.prob.last_idx
        B = idx.shape[0]
        cnt = np.stack([(idx == k).sum(axis=0) for k in range(self.prob.K)])
        self.div[t] = 1.0 - cnt.max(axis=0).mean() / B
        if self.best_idx is None or self.best_f < prev:
            new = idx[int(np.argmin(F))].copy()
            self.chg[t] = 0 if self.best_idx is None else float((new != self.best_idx).sum())
            self.best_idx = new
        self.dist[t] = float((idx != self.best_idx[None, :]).mean())


# =============================================================================
# İşler
# =============================================================================

def job_name(suite, img, K, enc, res, pop, algo, run):
    return f"{suite}_{img}_K{K}_{enc}_r{res}_p{pop}_{algo}_run{run:02d}.npz"


def build_jobs(suites, raw_dir):
    jobs = []
    for sname, s in suites.items():
        for img in s["images"]:
            for res in s["resolutions"]:
                for pop in s["pops"]:
                    for algo in ALGO_ORDER:
                        for run in range(s["runs"]):
                            jobs.append(dict(suite=sname, img=img, K=s["K"], enc=s["encoding"],
                                             res=res, pop=pop, algo=algo, run=run,
                                             iters=sorted(s["iters"]), diag=s["diag"],
                                             out=os.path.join(raw_dir, job_name(sname, img, s["K"], s["encoding"],
                                                                                res, pop, algo, run))))
    return jobs


def job_cost(j):
    T = sum(j["iters"]) if ALGO_INFO[j["algo"]]["t_dependent"] else max(j["iters"])
    return j["pop"] * T * COST.get(j["res"], (j["res"] / 16) ** 2) * (1.15 if j["diag"] else 1.0)


def job_ok(j):
    try:
        with np.load(j["out"]) as z:
            return all(f"hist_{T}" in z.files for T in j["iters"])
    except Exception:
        return False


def run_job(j):
    img_idx = IMAGES[j["img"]][0]
    res, pop, algo, run, K = j["res"], j["pop"], j["algo"], j["run"], j["K"]
    target = load_target(j["img"], res, K)
    D = res * res
    seed = [MASTER_SEED, img_idx, res, pop, run]                 # ana deneyle aynı şema
    g = np.random.default_rng(np.random.SeedSequence(seed))
    X0 = g.random((pop, D))                                      # tüm algoritmalar için ortak
    shift = g.integers(0, K, size=D) if j["enc"] == "shifted" else np.zeros(D, dtype=np.int64)
    aid = ALGO_ORDER.index(algo)
    t_dep = ALGO_INFO[algo]["t_dependent"]
    iters = j["iters"]
    data = {"target": target.astype(np.float32)}
    for T in (iters if t_dep else [max(iters)]):
        prob = ProblemK(target, shift, K)
        rng = np.random.default_rng(np.random.SeedSequence(seed + [100 + aid] + ([T] if t_dep else [])))
        cps = [T] if t_dep else iters
        rec = DiagRecorder(T, cps, prob, j["diag"])
        t0 = time.perf_counter()
        F = prob.evaluate(X0)
        rec(0, X0, F)
        ALGOS[algo](prob, X0.copy(), F, T, rng, rec)
        total = time.perf_counter() - t0
        assert prob.nfe == pop * (T + 1)
        for Tc in cps:
            data[f"hist_{Tc}"] = rec.hist[:Tc + 1].astype(np.float32)
            data[f"img_{Tc}"] = prob.P[prob.decode_idx(rec.snap[Tc])[0]].reshape(res, res).astype(np.float32)
            data[f"time_{Tc}"] = np.float64(rec.snap_time[Tc])
            data[f"nfe_{Tc}"] = np.int64(pop * (Tc + 1))
            if j["diag"]:
                data[f"div_{Tc}"] = rec.div[:Tc + 1]
                data[f"dist_{Tc}"] = rec.dist[:Tc + 1]
                data[f"chg_{Tc}"] = rec.chg[:Tc + 1]
        data[f"total_time_T{T}"] = np.float64(total)
    data["meta"] = np.array(json.dumps({k: j[k] for k in ("suite", "img", "K", "enc", "res", "pop", "algo", "run")}))
    tmp = j["out"] + ".tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, j["out"])
    return j["out"]


def env_info():
    import scipy
    info = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), cpu_count=os.cpu_count())
    try:
        import subprocess
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if "model name" in line:
                    info["cpu"] = line.split(":", 1)[1].strip(); break
        elif sys.platform == "win32":
            info["cpu"] = platform.processor()
    except Exception:
        pass
    return info


def cmd_run(args, suites):
    out = args.out
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    log = Log(os.path.join(out, "log.txt"))
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(suites=suites, master_seed=MASTER_SEED), f, ensure_ascii=False, indent=2)
    import shutil
    for fn in ("ek_deney.py", "deney.py"):
        try:
            shutil.copy2(os.path.join(HERE, fn), os.path.join(out, "kullanilan_" + fn))
        except Exception:
            pass
    jobs = build_jobs(suites, raw)
    todo = [j for j in jobs if not job_ok(j)]
    workers = args.workers or max(1, (os.cpu_count() or 2) - 2)
    log(f"Toplam iş: {len(jobs)} | tamamlanmış: {len(jobs) - len(todo)} | kalan: {len(todo)} | işçi: {workers}")
    if not todo:
        log("Tüm işler tamamlanmış."); return
    # Kalibrasyon -> tahmini süre
    prob = ProblemK(np.random.default_rng(0).choice(palette(3), (16, 16)), np.zeros(256, int), 3)
    X = np.random.default_rng(1).random((100, 256)); prob.evaluate(X)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 1.0:
        prob.evaluate(X); n += 100
    us16 = (time.perf_counter() - t0) / n * 1e6
    est = sum(job_cost(j) for j in todo) * us16 * 1e-6 * 1.4 / workers
    log(f"Tahmini süre: ~{fmt_dur(est)} (16x16 değerlendirme: {us16:.1f} µs)")
    info = dict(env=env_info(), started=now(), workers=workers, estimated_seconds=est)
    todo.sort(key=lambda j: -job_cost(j))
    tot = sum(job_cost(j) for j in todo)
    done, nd, nf, t0, last = 0.0, 0, 0, time.perf_counter(), 0.0
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, j): j for j in todo}
        for fu in cf.as_completed(futs):
            j = futs[fu]
            try:
                fu.result(); nd += 1
            except Exception as e:
                nf += 1
                with open(os.path.join(out, "hatali_isler.txt"), "a", encoding="utf-8") as f:
                    f.write(f"{now()} {os.path.basename(j['out'])}: {e!r}\n{traceback.format_exc()}\n")
                log(f"HATA: {os.path.basename(j['out'])}: {e!r}")
            done += job_cost(j)
            el = time.perf_counter() - t0
            if el - last > 30 or nd + nf == len(todo):
                last = el; fr = done / tot
                log(f"İlerleme: {nd + nf}/{len(todo)} (%{100 * fr:5.1f}) | geçen {fmt_dur(el)} | "
                    f"kalan ~{fmt_dur(el / fr * (1 - fr)) if fr > 0 else '?'} | hata {nf}")
    info.update(finished=now(), elapsed_seconds=time.perf_counter() - t0, failed=nf)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    log(f"Ek deneyler bitti. Süre: {fmt_dur(info['elapsed_seconds'])} | hatalı iş: {nf}")


# =============================================================================
# Seri süre ölçümü (çalışma süresi)
# =============================================================================

def cmd_zaman(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "log.txt"))
    T, N, reps = (100, 20, 2) if args.quick else (1000, 100, 3)
    rows = []
    log(f"Seri süre ölçümü başlıyor (tek çekirdek; T={T}, Pop={N}, {reps} tekrar). "
        "Bu sırada bilgisayarı başka işle meşgul etmeyin.")
    for res in (16, 32):
        target = load_target("img1", res, 3)
        D = res * res
        X = np.random.default_rng(0).random((N, D))
        prob = ProblemK(target, np.random.default_rng(1).integers(0, 3, D), 3)
        t0 = time.perf_counter()
        for _ in range(T + 1):
            prob.evaluate(X)
        ssim_only = time.perf_counter() - t0
        for algo in ALGO_ORDER:
            ts = []
            for r in range(reps):
                g = np.random.default_rng([5, res, r])
                X0 = g.random((N, D)); sh = g.integers(0, 3, D)
                p = ProblemK(target, sh, 3)
                rec = DiagRecorder(T, [T], p, False)
                t0 = time.perf_counter()
                F = p.evaluate(X0); rec(0, X0, F)
                ALGOS[algo](p, X0.copy(), F, T, np.random.default_rng([6, r]), rec)
                ts.append(time.perf_counter() - t0)
            t = float(np.median(ts))
            rows.append(dict(res=res, algo=algo, T=T, pop=N, nfe=N * (T + 1), sure_sn=t,
                             us_per_fe=t / (N * (T + 1)) * 1e6, sn_per_iter=t / T,
                             uygunluk_payi=min(1.0, ssim_only / t)))
            log(f"  {res}x{res} {algo:5s}: {t:7.2f} sn  ({rows[-1]['us_per_fe']:.1f} µs/değerlendirme, "
                f"uygunluk hesabının payı %{100 * rows[-1]['uygunluk_payi']:.0f})")
    with open(os.path.join(out, "zaman.json"), "w", encoding="utf-8") as f:
        json.dump(dict(env=env_info(), rows=rows), f, ensure_ascii=False, indent=2)
    log("Süre ölçümü bitti -> zaman.json")


# =============================================================================
# Analiz yardımcıları
# =============================================================================

SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "∞" if x == np.inf else "—"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, nd) >= 10:
        m /= 10; e += 1
    return f"{m:.{nd}f}×10{str(e).translate(SUP)}"


def pm(m, s):
    if m == 0 and s == 0:
        return "0"
    return f"{sci(m)} ± {sci(s)}"


def psnr_from_mse(mse):
    return np.inf if mse <= 0 else 10 * math.log10(1.0 / mse)


def load_ana(ana_dir, images_dir, log):
    """Ana deneyin ham sonuçları (deney.py çıktısı)."""
    import pandas as pd
    cfg = json.load(open(os.path.join(ana_dir, "config.json"), encoding="utf-8"))["cfg"]
    rows, H = [], {}
    for img in ("img1", "img2", "img3"):
        for res in cfg["resolutions"]:
            tgt = load_target(img, res, 3, images_dir)
            for pop in cfg["pops"]:
                for a in ALGO_ORDER:
                    for r in range(cfg["runs"]):
                        p = os.path.join(ana_dir, "raw", base.job_filename(img, res, pop, a, r))
                        if not os.path.exists(p):
                            continue
                        with np.load(p) as z:
                            for T in cfg["iters"]:
                                h = z[f"hist_{T}"]; im = z[f"img_{T}"]
                                mse = float(np.mean((im - tgt) ** 2))
                                hit = np.nonzero(h <= 0.01)[0]
                                rows.append(dict(suite="ana", img=img, K=3, enc="shifted", res=res, pop=pop,
                                                 T=T, algo=a, run=r, final=float(h[-1]),
                                                 acc=float(np.mean(np.isclose(im, tgt))), mse=mse,
                                                 hit001=int(hit[0]) if hit.size else np.nan))
                                if T == max(cfg["iters"]):
                                    H[("ana", img, 3, "shifted", res, pop, a, r)] = h
    log(f"Ana deney: {len(rows)} kayıt yüklendi.")
    return pd.DataFrame(rows), H


def load_ek(ek_dir, log):
    import pandas as pd
    raw = os.path.join(ek_dir, "raw")
    rows, H, DG = [], {}, {}
    if not os.path.isdir(raw):
        return pd.DataFrame(), H, DG
    for fn in sorted(os.listdir(raw)):
        if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
            continue
        with np.load(os.path.join(raw, fn)) as z:
            m = json.loads(str(z["meta"]))
            tgt = z["target"]
            Ts = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("hist_"))
            for T in Ts:
                h = z[f"hist_{T}"]; im = z[f"img_{T}"]
                hit = np.nonzero(h <= 0.01)[0]
                rows.append(dict(suite=m["suite"], img=m["img"], K=m["K"], enc=m["enc"], res=m["res"],
                                 pop=m["pop"], T=T, algo=m["algo"], run=m["run"], final=float(h[-1]),
                                 acc=float(np.mean(np.isclose(im, tgt))), mse=float(np.mean((im - tgt) ** 2)),
                                 hit001=int(hit[0]) if hit.size else np.nan))
            key = (m["suite"], m["img"], m["K"], m["enc"], m["res"], m["pop"], m["algo"], m["run"])
            H[key] = z[f"hist_{max(Ts)}"]
            if f"div_{max(Ts)}" in z.files:
                DG[key] = {k: z[f"{k}_{max(Ts)}"] for k in ("div", "dist", "chg")}
    log(f"Ek deneyler: {len(rows)} kayıt yüklendi.")
    return pd.DataFrame(rows), H, DG


def summarize(df):
    g = df.groupby(["suite", "img", "K", "enc", "res", "pop", "T", "algo"])
    s = g.agg(mean=("final", "mean"), std=("final", lambda x: x.std(ddof=1)), median=("final", "median"),
              best=("final", "min"), worst=("final", "max"), n=("final", "size"),
              exact=("final", lambda x: int((x == 0).sum())), acc=("acc", "mean"),
              acc_std=("acc", lambda x: x.std(ddof=1)), mse=("mse", "mean"),
              hit_rate=("hit001", lambda x: float(np.isfinite(x).mean())),
              hit_iter=("hit001", "mean")).reset_index()
    s["psnr"] = [psnr_from_mse(v) for v in s["mse"]]
    return s


def wilcoxon_z(x, y):
    """İki yönlü eşleşik Wilcoxon işaretli sıra testi.
    Dönüş: p, etki büyüklüğü r (eşleşik sıra-çift serili korelasyon, |W+ - W-| / (W+ + W-), 0-1), sıfır olmayan fark sayısı."""
    from scipy.stats import wilcoxon, rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    d = d[np.abs(d) > 1e-15]
    nz = int(d.size)
    if nz == 0:
        return 1.0, 0.0, 0
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    r = abs(wp - wm) / (wp + wm)
    try:
        p = float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    return p, float(r), nz


def pfmt(p):
    return f"{p:.3f}" if p >= 0.001 else sci(p)


def scen_matrix(s, keys):
    """Senaryo x algoritma ortalama hata matrisi (bloklar)."""
    piv = s.pivot_table(index=keys, columns="algo", values="mean")
    return piv[[a for a in ALGO_ORDER if a in piv.columns]].dropna()


def friedman_block(M):
    from scipy.stats import friedmanchisquare, rankdata
    B = M.values
    ranks = np.vstack([rankdata(b) for b in B]).mean(axis=0)
    stat, p = friedmanchisquare(*B.T)
    n, k = B.shape
    W = stat / (n * (k - 1))
    cd = base.NEMENYI_Q05.get(k, 3.031) * math.sqrt(k * (k + 1) / (6.0 * n))
    return dict(n=n, k=k, chi2=stat, df=k - 1, p=p, W=W, cd=cd, ranks=dict(zip(M.columns, ranks)))


# =============================================================================
# Çizelge yazımı
# =============================================================================

class Writer:
    def __init__(self, tdir):
        self.tdir = tdir
        self.sheets = {}
        self.md = []

    def table(self, name, title, df, note=None, md_df=None):
        df.to_csv(os.path.join(self.tdir, name + ".csv"), index=False, encoding="utf-8-sig")
        self.sheets[name[:31]] = df
        d = md_df if md_df is not None else df
        lines = [f"## {title}", "", "| " + " | ".join(map(str, d.columns)) + " |",
                 "|" + "---|" * len(d.columns)]
        for _, r in d.iterrows():
            lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v)
                                            for v in r.values) + " |")
        if note:
            lines += ["", f"*{note}*"]
        lines.append("")
        self.md += lines
        with open(os.path.join(self.tdir, name + ".md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def close(self):
        with open(os.path.join(self.tdir, "TUM_CIZELGELER.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.md))
        try:
            import pandas as pd
            with pd.ExcelWriter(os.path.join(self.tdir, "tum_cizelgeler.xlsx")) as xw:
                for k, v in self.sheets.items():
                    v.to_excel(xw, sheet_name=k, index=False)
        except Exception:
            pass


def error_table(s, suite, img_list, K, enc, res, labels):
    """Ana çizelge biçimi: Görüntü | Pop. | İter. | 8 algoritma (bilimsel gösterim, en iyi kalın)."""
    import pandas as pd
    rows_md, rows_csv = [], []
    sub = s[(s.suite == suite) & (s.K == K) & (s.enc == enc) & (s.res == res)]
    for img in img_list:
        for pop in sorted(sub["pop"].unique()):
            for T in sorted(sub["T"].unique()):
                q = sub[(sub.img == img) & (sub["pop"] == pop) & (sub["T"] == T)].set_index("algo")
                if q.empty:
                    continue
                mn = q["mean"].min()
                r_md = {"Görüntü": labels[img] if (pop == min(sub["pop"]) and T == min(sub["T"])) else "",
                        "Pop.": pop if T == min(sub["T"]) else "", "İter.": T}
                r_csv = {"Görüntü": labels[img], "Pop.": pop, "İter.": T}
                for a in ALGO_ORDER:
                    if a not in q.index:
                        continue
                    txt = pm(q.loc[a, "mean"], q.loc[a, "std"])
                    r_csv[LABEL[a]] = txt
                    r_md[LABEL[a]] = f"**{txt}**" if q.loc[a, "mean"] == mn else txt
                rows_md.append(r_md); rows_csv.append(r_csv)
    return pd.DataFrame(rows_csv), pd.DataFrame(rows_md)


# =============================================================================
# Şekiller
# =============================================================================

def fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "font.family": "DejaVu Sans", "font.size": 8.5})
    return plt


COLORS = dict(zip(ALGO_ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
                               "#e377c2", "#555555"]))
LS = {a: ("--" if a in ("DE-H", "EA") else "-") for a in ALGO_ORDER}


def save(fig, path):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=600 if ext == "png" else None)


def conv_grid(plt, H, rows, cols, key_fn, path, runs, row_lab, col_lab):
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.4 * len(cols) + 0.6, 2.2 * len(rows) + 0.8),
                           sharex=True, sharey=True, squeeze=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            a_ = ax[i, j]
            for a in ALGO_ORDER:
                hs = [H[key_fn(r, c, a, k)] for k in range(runs) if key_fn(r, c, a, k) in H]
                if not hs:
                    continue
                M = np.vstack(hs).astype(float); m = M.mean(0)
                s = M.std(0, ddof=1) if len(hs) > 1 else np.zeros_like(m)
                x = np.arange(M.shape[1])
                a_.plot(x, m, LS[a], color=COLORS[a], lw=1.0, label=LABEL[a])
                a_.fill_between(x, np.clip(m - s, 0, None), m + s, color=COLORS[a], alpha=0.12, lw=0)
            a_.set_ylim(0, 1); a_.grid(alpha=0.3, lw=0.4); a_.tick_params(labelsize=7)
            if i == 0:
                a_.set_title(col_lab(c), fontsize=8.5)
            if j == 0:
                a_.set_ylabel(row_lab(r) + "\n1 − SSIM")
            if i == len(rows) - 1:
                a_.set_xlabel("İterasyon")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.94, bottom=0.14 if len(rows) < 3 else 0.1,
                        wspace=0.08, hspace=0.15)
    save(fig, path); plt.close(fig)


def median_image(raw_dir, name_fn, runs, T):
    F, I = [], []
    for k in range(runs):
        p = os.path.join(raw_dir, name_fn(k))
        if not os.path.exists(p):
            continue
        with np.load(p) as z:
            F.append(float(z[f"hist_{T}"][-1])); I.append(z[f"img_{T}"])
    if not F:
        return None, None
    i = int(np.argsort(F)[len(F) // 2])
    return I[i], F[i]


# =============================================================================
# ANALİZ
# =============================================================================

def cmd_analyze(args, suites):
    import warnings
    warnings.filterwarnings("ignore")
    import pandas as pd
    plt = fig_setup()
    out = os.path.join(args.out, "revizyon_ciktilari")
    tdir, fdir = os.path.join(out, "cizelgeler"), os.path.join(out, "sekiller")
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    log = Log(os.path.join(args.out, "log.txt"))
    W = Writer(tdir)
    labels = {k: v[1] for k, v in IMAGES.items()}
    rep = ["# Revizyon analiz raporu", f"Oluşturulma: {now()}", ""]

    frames, H = [], {}
    if args.ana and os.path.isdir(args.ana):
        da, Ha = load_ana(args.ana, os.path.join(HERE, "images"), log); frames.append(da); H.update(Ha)
    else:
        log("UYARI: --ana klasörü bulunamadı; ana deneye ait analizler atlanacak.")
    de, He, DG = load_ek(args.out, log)
    if not de.empty:
        frames.append(de); H.update(He)
    if not frames:
        sys.exit("HATA: analiz edilecek veri yok.")
    df = pd.concat(frames, ignore_index=True)
    s = summarize(df)
    s.to_csv(os.path.join(tdir, "ozet_tum_senaryolar.csv"), index=False, encoding="utf-8-sig")
    has_ana = (s.suite == "ana").any()

    # ------------------------------------------------------------------ ANA DENEY
    if has_ana:
        ana = s[s.suite == "ana"]
        # (1) Çizelge 2-4: bilimsel gösterim
        for res in sorted(ana.res.unique()):
            csv, md = error_table(s, "ana", ["img1", "img2", "img3"], 3, "shifted", res, labels)
            W.table(f"C_final_hata_{res}x{res}",
                    f"Final hata (1−SSIM), {res}×{res}, ortalama ± std (30 çalıştırma)", csv,
                    "Kalın: en düşük ortalama hata. 0: 30 çalıştırmanın tamamında hata tam olarak sıfırdır.", md)
        # (2) Doğru piksel oranı ve PSNR (T = 5000)
        Tm = ana["T"].max()
        rows = []
        for res in sorted(ana.res.unique()):
            for img in ("img1", "img2", "img3"):
                for pop in sorted(ana["pop"].unique()):
                    q = ana[(ana.res == res) & (ana.img == img) & (ana["pop"] == pop) & (ana["T"] == Tm)].set_index("algo")
                    r = {"Çöz.": f"{res}×{res}", "Görüntü": labels[img], "Pop.": pop}
                    for a in ALGO_ORDER:
                        ps = q.loc[a, "psnr"]
                        r[LABEL[a]] = f"{100 * q.loc[a, 'acc']:.1f} / {'∞' if not np.isfinite(ps) else f'{ps:.1f}'}"
                    rows.append(r)
        W.table("C_dogru_piksel_psnr", f"Doğru piksel oranı (%) / PSNR (dB), T = {Tm}",
                pd.DataFrame(rows), "PSNR, 30 çalıştırmanın ortalama MSE değerinden hesaplanmıştır; "
                "∞: tüm çalıştırmalarda hedef birebir üretilmiştir. Rastgele bir 3 tonlu görüntünün beklenen "
                "doğru piksel oranı %33.3'tür.")
        # (3) Senaryo bazında en iyi - ikinci en iyi Wilcoxon
        rows = []
        for (img, res, pop, T), q in ana.groupby(["img", "res", "pop", "T"]):
            q = q.set_index("algo").sort_values("mean")
            b, sec = q.index[0], q.index[1]
            fb = df[(df.suite == "ana") & (df.img == img) & (df.res == res) & (df["pop"] == pop) & (df["T"] == T)]
            x = fb[fb.algo == b].sort_values("run").final.values
            ps = []
            for a in q.index[1:]:
                y = fb[fb.algo == a].sort_values("run").final.values
                ps.append((a,) + wilcoxon_z(x, y))
            padj = base.holm([p for _, p, _, _ in ps])
            p2 = [(a, p, r_, n_, ph) for (a, p, r_, n_), ph in zip(ps, padj)]
            a2 = p2[0]
            rows.append({"Çöz.": f"{res}×{res}", "Görüntü": labels[img], "Pop.": pop, "İter.": T,
                         "En iyi": LABEL[b], "İkinci": LABEL[a2[0]], "p (Holm)": pfmt(a2[4]),
                         "r": f"{a2[2]:.2f}", "Anlamlı fark (en iyiye karşı)": sum(ph < 0.05 for *_, ph in p2)})
        rows.sort(key=lambda r: (r["Çöz."], r["Görüntü"], r["Pop."], r["İter."]))
        W.table("C_wilcoxon_senaryo", "Senaryo bazında en iyi algoritmanın ikinci en iyiye karşı Wilcoxon sonucu",
                pd.DataFrame(rows), "İki yönlü eşleşik Wilcoxon işaretli sıra testi (30 çalıştırma), en iyi algoritma "
                "diğer 7 algoritmayla karşılaştırılmış ve Holm düzeltmesi uygulanmıştır. r: eşleşik sıra-çift serili korelasyon (etki büyüklüğü, 0–1). "
                "Son sütun, en iyi algoritmadan anlamlı biçimde kötü olan algoritma sayısıdır (en fazla 7).")
        # (4) İkili Wilcoxon: 54 senaryo ortalaması üzerinden 28 çift
        M = scen_matrix(ana, ["img", "res", "pop", "T"])
        prs = []
        for i, a in enumerate(M.columns):
            for b2 in M.columns[i + 1:]:
                p, r_, n_ = wilcoxon_z(M[a].values, M[b2].values)
                win = int((M[a] < M[b2]).sum()); lose = int((M[a] > M[b2]).sum())
                prs.append([LABEL[a], LABEL[b2], win, lose, len(M) - win - lose, p, r_])
        padj = base.holm([x[5] for x in prs])
        pr_df = pd.DataFrame([dict(**{"Algoritma A": x[0], "Algoritma B": x[1], "A daha iyi": x[2],
                                      "B daha iyi": x[3], "Eşit": x[4], "p": pfmt(x[5]), "p (Holm)": pfmt(ph),
                                      "r": f"{x[6]:.2f}", "Sonuç (α = 0.05)": ("anlamlı" if ph < 0.05 else "anlamlı değil")})
                              for x, ph in zip(prs, padj)])
        W.table("C_wilcoxon_ikili", "İkili Wilcoxon karşılaştırmaları (54 senaryonun ortalama hataları üzerinden)",
                pr_df, "Her senaryo bir blok, değer o senaryodaki 30 çalıştırmanın ortalama hatasıdır. 28 çift için "
                "Holm düzeltmesi uygulanmıştır. r: eşleşik sıra-çift serili korelasyon (etki büyüklüğü, 0–1).")
        # (5) Friedman: tümü, görüntü bazında, çözünürlük bazında
        frs = []
        scopes = [("Tüm senaryolar", ana)] + [(f"{labels[i]}", ana[ana.img == i]) for i in ("img1", "img2", "img3")] \
            + [(f"{r}×{r}", ana[ana.res == r]) for r in sorted(ana.res.unique())]
        for name, sub in scopes:
            fr = friedman_block(scen_matrix(sub, ["img", "res", "pop", "T"]))
            row = {"Kapsam": name, "Blok (n)": fr["n"], "χ²": f"{fr['chi2']:.2f}", "sd": fr["df"],
                   "p": sci(fr["p"]), "Kendall W": f"{fr['W']:.3f}", "Nemenyi KF": f"{fr['cd']:.2f}"}
            for a in ALGO_ORDER:
                row[LABEL[a]] = f"{fr['ranks'][a]:.2f}"
            frs.append(row)
            if name == "Tüm senaryolar":
                base.draw_cd_diagram({LABEL[a]: fr["ranks"][a] for a in ALGO_ORDER}, fr["cd"],
                                     f"Kritik fark diyagramı (Friedman p = {sci(fr['p'])})",
                                     os.path.join(fdir, "S_kritik_fark"), lambda f, p: save(f, p))
                rep += [f"Friedman (tümü): χ² = {fr['chi2']:.2f}, sd = {fr['df']}, p = {fr['p']:.3e}, "
                        f"W = {fr['W']:.3f}, KF = {fr['cd']:.3f}"]
        W.table("C_friedman", "Friedman testi ve ortalama sıralar", pd.DataFrame(frs),
                "Bloklar: görüntü × çözünürlük × popülasyon × iterasyon senaryolarıdır; her blokta değer 30 "
                "çalıştırmanın ortalama hatasıdır. sd = k − 1. Kendall W etki büyüklüğüdür (0–1). "
                "KF: Nemenyi kritik farkı (α = 0.05). Sıra 1 en iyidir.")
        # (6) Süre
        zp = os.path.join(args.out, "zaman.json")
        if os.path.exists(zp):
            z = json.load(open(zp, encoding="utf-8"))
            zr = pd.DataFrame(z["rows"])
            rows = []
            for a in ALGO_ORDER:
                r = {"Algoritma": LABEL[a], "Değerlendirme sayısı": "N × (T + 1)"}
                for res in (16, 32):
                    q = zr[(zr.algo == a) & (zr.res == res)]
                    if q.empty:
                        continue
                    q = q.iloc[0]
                    r[f"{res}×{res} µs/değ."] = f"{q.us_per_fe:.1f}"
                    r[f"{res}×{res} uygunluk payı (%)"] = f"{100 * q.uygunluk_payi:.0f}"
                    h = ana[(ana.algo == a) & (ana.res == res) & (ana["pop"] == 100) & (ana["T"] == Tm)]
                    hr = float(h.hit_rate.mean())
                    hi = float(np.nanmean(h.hit_iter)) if hr > 0 else np.nan
                    r[f"{res}×{res} 0.01'e süre (sn)"] = "ulaşılamadı" if not np.isfinite(hi) else \
                        f"{hi * q.sn_per_iter * (100 / q['pop']):.1f}"
                rows.append(r)
            W.table("C_sure", "Hesaplama maliyeti (seri, tek çekirdek ölçüm)", pd.DataFrame(rows),
                    f"Ölçüm: Görüntü 1, Pop = {zr['pop'].iloc[0]}, T = {zr['T'].iloc[0]}, medyan süre. "
                    "Uygunluk payı: toplam sürenin SSIM hesabına harcanan kısmı. 0.01'e süre: Pop = 100, "
                    "T = 5000 senaryolarında ortalama hatanın 0.01'in altına indiği iterasyonun ortalaması × "
                    "iterasyon başına süre. Tüm algoritmalarda değerlendirme sayısı eşittir. "
                    f"Donanım: {z['env'].get('cpu', z['env'].get('processor', ''))}")
        # (7) Pop = 50 yakınsama eğrileri
        for pop in sorted(ana["pop"].unique()):
            conv_grid(plt, H, ["img1", "img2", "img3"], sorted(ana.res.unique()),
                      lambda r, c, a, k, pop=pop: ("ana", r, 3, "shifted", c, pop, a, k),
                      os.path.join(fdir, f"S_yakinsama_ana_p{pop}"), 30, lambda r: labels[r],
                      lambda c: f"{c}×{c}")

    # ------------------------------------------------------------------ KODLAMA
    if (s.suite == "kodlama").any() and has_ana:
        k = s[s.suite == "kodlama"]; a0 = s[(s.suite == "ana") & s.res.isin(k.res.unique())]
        rows, det = [], []
        for a in ALGO_ORDER:
            better = worse = same = 0; ms, mo = [], []
            for (img, res, pop, T), q in k[k.algo == a].groupby(["img", "res", "pop", "T"]):
                x = df[(df.suite == "ana") & (df.algo == a) & (df.img == img) & (df.res == res) &
                       (df["pop"] == pop) & (df["T"] == T)].sort_values("run").final.values
                y = df[(df.suite == "kodlama") & (df.algo == a) & (df.img == img) & (df.res == res) &
                       (df["pop"] == pop) & (df["T"] == T)].sort_values("run").final.values
                n = min(len(x), len(y))
                if n == 0:
                    continue
                p, r_, _ = wilcoxon_z(x[:n], y[:n])
                ms.append(x.mean()); mo.append(y.mean())
                if p < 0.05 and np.median(y[:n] - x[:n]) < 0:
                    better += 1
                elif p < 0.05 and np.median(y[:n] - x[:n]) > 0:
                    worse += 1
                else:
                    same += 1
                det.append(dict(algo=LABEL[a], img=labels[img], res=res, pop=pop, T=T, rastgele=x.mean(),
                                sabit=y.mean(), p=p, r=r_))
            rows.append({"Algoritma": LABEL[a], "Ort. hata (rastgele)": sci(np.mean(ms)),
                         "Ort. hata (sabit)": sci(np.mean(mo)), "Sabit daha iyi": better,
                         "Fark yok": same, "Sabit daha kötü": worse})
        W.table("C_kodlama", "Sabit ve rastgele ton kodlamasının karşılaştırılması (Görüntü 1–3, 16×16 ve 32×32)",
                pd.DataFrame(rows), "Aynı başlangıç popülasyonu ve aynı algoritma tohumuyla eşleşik 30 çalıştırma; "
                "senaryo bazında iki yönlü Wilcoxon (α = 0.05). Sayılar senaryo adetidir.")
        pd.DataFrame(det).to_csv(os.path.join(tdir, "kodlama_ayrinti.csv"), index=False, encoding="utf-8-sig")
        frs = []
        for name, sub in (("Rastgele kodlama", a0), ("Sabit kodlama", k)):
            fr = friedman_block(scen_matrix(sub, ["img", "res", "pop", "T"]))
            row = {"Kodlama": name, "χ²": f"{fr['chi2']:.2f}", "p": sci(fr["p"]), "Kendall W": f"{fr['W']:.3f}"}
            row.update({LABEL[a]: f"{fr['ranks'][a]:.2f}" for a in ALGO_ORDER})
            frs.append(row)
        W.table("C_kodlama_siralama", "Kodlama türüne göre Friedman ortalama sıraları (16×16 ve 32×32)",
                pd.DataFrame(frs))
        # şekil: 32x32, pop 100, T max — çubuk grafik
        Tm = k["T"].max()
        rl = sorted(k.res.unique())
        fig, ax = plt.subplots(1, len(rl), figsize=(3.6 * len(rl), 2.8), sharey=True, squeeze=False)
        ax = ax[0]
        for j, res in enumerate(rl):
            xr = np.arange(len(ALGO_ORDER)); w = 0.38
            vr = [a0[(a0.algo == a) & (a0.res == res) & (a0["pop"] == 100) & (a0["T"] == Tm)]["mean"].mean() for a in ALGO_ORDER]
            vs = [k[(k.algo == a) & (k.res == res) & (k["pop"] == 100) & (k["T"] == Tm)]["mean"].mean() for a in ALGO_ORDER]
            ax[j].bar(xr - w / 2, vr, w, label="Rastgele kodlama", color="#4c72b0")
            ax[j].bar(xr + w / 2, vs, w, label="Sabit kodlama", color="#dd8452")
            ax[j].set_xticks(xr); ax[j].set_xticklabels([LABEL[a] for a in ALGO_ORDER], rotation=45, fontsize=7)
            ax[j].set_title(f"{res}×{res}", fontsize=8.5); ax[j].grid(axis="y", alpha=0.3)
        ax[0].set_ylabel("Ortalama 1 − SSIM")
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, os.path.join(fdir, "S_kodlama")); plt.close(fig)

    # ------------------------------------------------------------------ GERÇEK GÖRÜNTÜLER
    if (s.suite == "gercek").any():
        gk = s[s.suite == "gercek"]
        for res in sorted(gk.res.unique()):
            csv, md = error_table(s, "gercek", ["camera", "cell"], 3, "shifted", res, labels)
            W.table(f"C_gercek_{res}x{res}", f"Gerçek görüntülerde final hata (1−SSIM), {res}×{res}", csv,
                    "Kalın: en düşük ortalama hata. 0: 30 çalıştırmanın tamamında hata tam olarak sıfırdır.", md)
        Tm = gk["T"].max(); rows = []
        for res in sorted(gk.res.unique()):
            for img in ("camera", "cell"):
                q = gk[(gk.res == res) & (gk.img == img) & (gk["pop"] == 100) & (gk["T"] == Tm)].set_index("algo")
                if q.empty:
                    continue
                r = {"Çöz.": f"{res}×{res}", "Görüntü": img}
                for a in ALGO_ORDER:
                    ps = q.loc[a, "psnr"]
                    r[LABEL[a]] = f"{100 * q.loc[a, 'acc']:.1f} / {'∞' if not np.isfinite(ps) else f'{ps:.1f}'}"
                rows.append(r)
        W.table("C_gercek_piksel_psnr", f"Gerçek görüntülerde doğru piksel oranı (%) / PSNR (dB), Pop = 100, T = {Tm}",
                pd.DataFrame(rows))
        fr = friedman_block(scen_matrix(gk, ["img", "res", "pop", "T"]))
        row = {"Kapsam": "Gerçek görüntüler", "Blok (n)": fr["n"], "χ²": f"{fr['chi2']:.2f}", "sd": fr["df"],
               "p": sci(fr["p"]), "Kendall W": f"{fr['W']:.3f}"}
        row.update({LABEL[a]: f"{fr['ranks'][a]:.2f}" for a in ALGO_ORDER})
        W.table("C_gercek_friedman", "Gerçek görüntülerde Friedman testi ve ortalama sıralar", pd.DataFrame([row]))
        conv_grid(plt, H, ["camera", "cell"], sorted(gk.res.unique()),
                  lambda r, c, a, k_: ("gercek", r, 3, "shifted", c, 100, a, k_),
                  os.path.join(fdir, "S_yakinsama_gercek"), 30, lambda r: r, lambda c: f"{c}×{c}")

    # ------------------------------------------------------------------ PALET 5 + görüntü ızgarası
    if (s.suite == "palet5").any():
        p5 = s[s.suite == "palet5"]; Tm = p5["T"].max(); rows = []
        for res in sorted(p5.res.unique()):
            for img in ("img1", "camera", "cell"):
                ref_suite = "ana" if img == "img1" else "gercek"
                for Kx, suite in ((3, ref_suite), (5, "palet5")):
                    q = s[(s.suite == suite) & (s.img == img) & (s.res == res) & (s["pop"] == 100) &
                          (s["T"] == Tm) & (s.K == Kx)].set_index("algo")
                    if q.empty:
                        continue
                    r = {"Çöz.": f"{res}×{res}", "Görüntü": labels[img], "Ton": Kx}
                    for a in ALGO_ORDER:
                        r[LABEL[a]] = f"{sci(q.loc[a, 'mean'])} ({100 * q.loc[a, 'acc']:.0f}%)"
                    rows.append(r)
        W.table("C_palet", f"3 ve 5 tonlu palette ortalama final hata (doğru piksel oranı), Pop = 100, T = {Tm}",
                pd.DataFrame(rows))
        fr = friedman_block(scen_matrix(p5, ["img", "res", "pop", "T"]))
        row = {"Kapsam": "5 tonlu palet", "Blok (n)": fr["n"], "χ²": f"{fr['chi2']:.2f}", "p": sci(fr["p"]),
               "Kendall W": f"{fr['W']:.3f}"}
        row.update({LABEL[a]: f"{fr['ranks'][a]:.2f}" for a in ALGO_ORDER})
        W.table("C_palet_friedman", "5 tonlu palette Friedman ortalama sıraları", pd.DataFrame([row]))
        # Görüntü ızgarası: camera/cell x 3/5 ton, 32x32 (yoksa en büyük), Pop 100, T max
        res = max(p5.res.unique()); raw = os.path.join(args.out, "raw")
        lines = []
        for img in ("camera", "cell"):
            for Kx, suite in ((3, "gercek"), (5, "palet5")):
                lines.append((img, Kx, suite))
        fig, ax = plt.subplots(len(lines), 9, figsize=(9.6, 1.25 * len(lines) + 0.3), squeeze=False)
        for i, (img, Kx, suite) in enumerate(lines):
            ax[i, 0].imshow(load_target(img, res, Kx), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax[i, 0].set_ylabel(f"{img}\n{Kx} ton", rotation=0, labelpad=22, va="center", fontsize=7.5)
            for c, a in enumerate(ALGO_ORDER):
                im, f = median_image(raw, lambda kk, img=img, Kx=Kx, suite=suite, a=a:
                                     job_name(suite, img, Kx, "shifted", res, 100, a, kk), 30, Tm)
                if im is not None:
                    ax[i, c + 1].imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                    ax[i, c + 1].text(0.5, -0.07, sci(f), transform=ax[i, c + 1].transAxes, ha="center",
                                      va="top", fontsize=6.5)
        ax[0, 0].set_title("Hedef", fontsize=8)
        for c, a in enumerate(ALGO_ORDER):
            ax[0, c + 1].set_title(LABEL[a], fontsize=8)
        for a_ in ax.ravel():
            a_.set_xticks([]); a_.set_yticks([])
        fig.subplots_adjust(wspace=0.08, hspace=0.35, left=0.08, right=0.995, top=0.93, bottom=0.03)
        save(fig, os.path.join(fdir, f"S_gercek_palet_goruntuler_{res}x{res}")); plt.close(fig)

    # ------------------------------------------------------------------ TANI
    if DG:
        # Ana deneyle birebir aynılık kontrolü
        if has_ana:
            # DE ve DE-H, deney.py'deki _three_distinct içinde np.argpartition kullanır. Seçilen üç birey
            # her makinede aynıdır, ancak sıraları (r1, r2, r3) işlemci mimarisine göre (ARM/x86) değişebilir.
            # Bu nedenle bu iki algoritma farklı bir makinede birebir değil, istatistiksel olarak tekrar edilir.
            plat = {"DE", "DE-H"}
            dx, dp = [], {}
            for key, h in He.items():
                if key[0] != "tani":
                    continue
                _, img, _, _, res, pop, a, r = key
                ka = ("ana", img, 3, "shifted", res, pop, a, r)
                if ka in H:
                    d = float(np.max(np.abs(H[ka].astype(float) - h.astype(float))))
                    if a in plat:
                        dp.setdefault(a, ([], []))
                        dp[a][0].append(float(H[ka][-1])); dp[a][1].append(float(h[-1]))
                    else:
                        dx.append(d)
            msg = (f"Tanı çalıştırmalarının ana deneyle uyumu (GA, PSO, WOA, MFO, SMA, EA): {len(dx)} çalıştırma, "
                   f"en büyük fark = {max(dx) if dx else float('nan'):.2e} (0 olmalı)")
            for a, (fa, fe) in sorted(dp.items()):
                from scipy.stats import mannwhitneyu
                pv = mannwhitneyu(fa, fe).pvalue if len(fa) > 2 else float("nan")
                msg += (f"\n  {a}: işlemciye bağlı sıra farkı nedeniyle istatistiksel karşılaştırma; nihai hata "
                        f"ort. ana {np.mean(fa):.4f} / tekrar {np.mean(fe):.4f}, Mann-Whitney p = {pv:.3f}")
            log(msg); rep.append(msg)
        res_list = sorted({k[4] for k in DG})
        fig, ax = plt.subplots(len(res_list), 3, figsize=(7.6, 2.3 * len(res_list) + 0.6), squeeze=False)
        rows = []
        for i, res in enumerate(res_list):
            for a in ALGO_ORDER:
                ks = [k for k in DG if k[4] == res and k[6] == a]
                if not ks:
                    continue
                div = np.vstack([DG[k]["div"] for k in ks]).astype(float).mean(0)
                dist = np.vstack([DG[k]["dist"] for k in ks]).astype(float).mean(0)
                chg = np.vstack([np.cumsum(DG[k]["chg"]) / (res * res) for k in ks]).astype(float).mean(0)
                x = np.arange(len(div))
                ax[i, 0].plot(x, div, LS[a], color=COLORS[a], lw=1.0, label=LABEL[a])
                ax[i, 1].plot(x, dist, LS[a], color=COLORS[a], lw=1.0)
                ax[i, 2].plot(x, chg, LS[a], color=COLORS[a], lw=1.0)
                r = {"Çöz.": f"{res}×{res}", "Algoritma": LABEL[a]}
                for t in (0, 100, 500, 1000, len(div) - 1):
                    if t < len(div):
                        r[f"Çeşitlilik t={t}"] = f"{div[t]:.3f}"
                r["En iyide değişen piksel (toplam/D)"] = f"{chg[-1]:.2f}"
                last = np.vstack([DG[k]["chg"] for k in ks]).astype(float)
                nz = [np.nonzero(c)[0] for c in last]
                r["Son iyileşme iterasyonu (medyan)"] = int(np.median([z_[-1] if z_.size else 0 for z_ in nz]))
                rows.append(r)
            ax[i, 0].set_ylabel(f"{res}×{res}")
            for j, tt in enumerate(["Aday çeşitliliği", "En iyiden farklı piksel oranı",
                                    "En iyide değişen piksel (birikimli/D)"]):
                ax[i, j].grid(alpha=0.3, lw=0.4); ax[i, j].tick_params(labelsize=7)
                if i == 0:
                    ax[i, j].set_title(tt, fontsize=8)
                if i == len(res_list) - 1:
                    ax[i, j].set_xlabel("İterasyon")
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=7.5)
        fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.25 if len(res_list) == 1 else 0.13,
                            wspace=0.28, hspace=0.3)
        save(fig, os.path.join(fdir, "S_cesitlilik")); plt.close(fig)
        W.table("C_cesitlilik", "Aday çeşitliliği ve en iyi çözümdeki değişimler (Görüntü 1–3 ortalaması, Pop = 100)",
                pd.DataFrame(rows), "Çeşitlilik: her pikselde en sık tondan farklı tonda olan adayların oranının "
                "ortalaması (0: tüm adaylar aynı; üst sınır 2/3). Son iyileşme iterasyonu: en iyi çözümün son kez "
                "değiştiği iterasyon.")

    W.close()
    with open(os.path.join(out, "RAPOR.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep + ["", "Çizelgeler: cizelgeler/TUM_CIZELGELER.md ve tum_cizelgeler.xlsx",
                                 "Şekiller: sekiller/ (PNG 600 dpi, PDF, SVG)"]) + "\n")
    log(f"Analiz tamamlandı -> {out}")


# =============================================================================
# SELFTEST
# =============================================================================

def cmd_selftest(args):
    log = Log()
    ok = True
    rng = np.random.default_rng(0)
    for res in (16, 32):
        t = rng.choice(palette(3), (res, res)); sh = rng.integers(0, 3, res * res)
        X = rng.random((20, res * res))
        a = base.Problem(t, sh).evaluate(X); b = ProblemK(t, sh, 3).evaluate(X)
        d = float(np.max(np.abs(a - b))); ok &= d == 0
        log(f"K=3 problem, ana kodla birebir aynı ({res}x{res}): fark = {d:.1e}")
    for key in IMAGES:
        for K in (3, 5):
            tg = load_target(key, 16, K)
            log(f"Hedef {key:6s} K={K}: ton oranları " +
                "/".join(f"{100 * np.mean(np.isclose(tg, v)):.0f}" for v in palette(K)))
    if args.ana and os.path.isdir(args.ana):
        cfg = json.load(open(os.path.join(args.ana, "config.json"), encoding="utf-8"))["cfg"]
        tmp = os.path.join(args.out, "_selftest"); os.makedirs(tmp, exist_ok=True)
        for algo in ("GA", "PSO", "SMA"):
            j = dict(suite="tani", img="img1", K=3, enc="shifted", res=16, pop=50, algo=algo, run=0,
                     iters=[500] if ALGO_INFO[algo]["t_dependent"] else [500, 1000], diag=True,
                     out=os.path.join(tmp, f"{algo}.npz"))
            run_job(j)
            with np.load(j["out"]) as z, np.load(os.path.join(args.ana, "raw",
                                                              base.job_filename("img1", 16, 50, algo, 0))) as za:
                d = float(np.max(np.abs(z["hist_500"] - za["hist_500"])))
            ok &= d == 0
            log(f"Ana deneyin tekrarı ({algo}, Görüntü 1, 16x16, Pop 50, T 500): fark = {d:.1e}")
    else:
        log("Not: --ana verilmedi; ana deneyle tekrar karşılaştırması atlandı.")
    log("SELFTEST " + ("BAŞARILI" if ok else "BAŞARISIZ"))
    return ok


def main():
    ap = argparse.ArgumentParser(description="Ek deneyler ve analizler")
    ap.add_argument("command", choices=["selftest", "quick", "zaman", "run", "analyze", "all"])
    ap.add_argument("--ana", default="sonuclar", help="Ana deneyin sonuç klasörü (sonuclar)")
    ap.add_argument("--out", default=None, help="Ek deney çıktı klasörü (varsayılan: sonuclar_ek)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--suites", nargs="*", default=None, help="Yalnızca bu grupları çalıştır")
    args = ap.parse_args()
    quick = args.command == "quick"
    args.quick = quick
    if args.out is None:
        args.out = "sonuclar_ek_quick" if quick else "sonuclar_ek"
    os.makedirs(args.out, exist_ok=True)
    suites = dict(QUICK if quick else SUITES)
    if args.suites:
        suites = {k: v for k, v in suites.items() if k in args.suites}
    if args.command == "selftest":
        sys.exit(0 if cmd_selftest(args) else 1)
    if args.command in ("all",):
        if not cmd_selftest(args):
            sys.exit("SELFTEST başarısız; durduruldu.")
    if args.command in ("zaman", "all", "quick"):
        if not os.path.exists(os.path.join(args.out, "zaman.json")) or args.command == "zaman":
            cmd_zaman(args)
    if args.command in ("run", "all", "quick"):
        cmd_run(args, suites)
    if args.command in ("analyze", "all", "quick"):
        cmd_analyze(args, suites)


if __name__ == "__main__":
    mp.freeze_support()
    main()
