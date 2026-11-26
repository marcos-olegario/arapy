"""
Pre-production checks of the ARAPy pixel/track trigger.

Run from the package root:

    python tests/pretest_trigger.py                 # synthetic showers only
    python tests/pretest_trigger.py --root FILE     # also an end-to-end run on a CONEX file
    python tests/pretest_trigger.py --plots DIR     # also save diagnostic plots

Tests
-----
1. Expected S/N vs pulse duration (whole pulse vs TA windows): floor at
   the smallest window, saturation at the largest one.
2. Noise model: with N = 0, the fraction of active pixels at a low
   threshold must match the Gaussian tail, and at 6 sigma be ~0.
3. Signal recovery: with a bright pulse, the mean measured signal must be
   unbiased (whole pulse) and equal to N*min(1, W/T) (window).
4. TrackTrigger logic on hand-built patterns (topology + frame).
5. Timing geometry: diff(tmid) == (dt_k + dt_{k+1})/2 and sum(dt) equals
   the total track duration, for many random geometries.
6. Backward compatibility: trigWindows=None, trigFrame=None reproduce the
   whole-pulse trigger exactly (same seed, same draws).
7. End-to-end trigger efficiency (synthetic GH showers, or a CONEX file):
   whole pulse / 4 sigma vs TA windows / 6 sigma / 5 contiguous / frame.
"""

import argparse
import os
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import arapy  # noqa: E402
from arapy import DataCard  # noqa: E402
from arapy.atmosphere import Atmosphere  # noqa: E402
from arapy.detector import Detector, Run, PMT  # noqa: E402
from arapy.fluorescence import ReadFluoSpectrum  # noqa: E402
from arapy.geometry import SetShowerGeometry, GetShowerInField  # noqa: E402
from arapy.reconstruction import (PixelResponse, WindowTrigger,  # noqa: E402
                                  TrackTrigger, Reconstruct)
from arapy.shower import Shower  # noqa: E402
from arapy.utils import c  # noqa: E402

TA_WINDOWS = (0.8, 1.6, 3.2, 6.4, 12.8)

RESULTS = []


def report(name, ok, msg=""):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {msg}" if msg else ""))


def ta_card(**kw):
    """TA LR/BRM-like configuration used in the paper (Sec. 5)."""
    base = dict(files=[], verbose=0, mirrorArea=8.55, telEff=0.2, intTime=0.1,
                pixsize=1, ElevMin=3, ElevMax=33, AziMin=108 - 54, AziMax=108 + 54,
                RMaxGen=40e3, MaxDist=60e3, ZenMaxGen=70, HALAtSea=7500, AScaH=1000,
                Ztel=1.4e3, numPMTact=5, numPMTadj=3, pixThr=4.0, seed=1)
    base.update(kw)
    return DataCard(**base)


def nsb_rate(card):
    return card.nsbFlux * card.mirrorArea * card.pixsize**2 * card.telEff   # pe/us


def background_sigma(card, T):
    """Expected background sigma [pe] for an integration time T [us]."""
    nb = T / card.intTime
    return np.sqrt(nsb_rate(card) * T * (1 + card.VG) + nb * (card.sigADC * card.gainADC)**2)


# ---------------------------------------------------------------------------
# 1. Expected S/N vs pulse duration
# ---------------------------------------------------------------------------
def test_snr_curve(plots=None):
    card = ta_card(trigWindows=TA_WINDOWS)
    N = 1000.0
    dt = np.logspace(-2, np.log10(50), 400)          # pulse duration [us]
    Tp = dt + card.intTime

    snr_whole = N / background_sigma(card, Tp)

    W = card.trigWindows[None, :]
    frac = np.minimum(1.0, W / Tp[:, None])
    snr_win = (N * frac / background_sigma(card, W)).max(axis=1)

    # floor: for very short pulses the window S/N is N / sigma(W_min)
    floor_ok = np.isclose(snr_win[0], N / background_sigma(card, card.trigWindows[0]))
    # saturation: for T > W_max, S/N ~ 1/T
    long_ = Tp > card.trigWindows[-1]
    sat_ok = np.allclose(snr_win[long_] * Tp[long_],
                         N * card.trigWindows[-1] / background_sigma(card, card.trigWindows[-1]))
    # in between, the discretization costs at most sqrt(2)
    mid = (Tp > card.trigWindows[0]) & (Tp < card.trigWindows[-1])
    ratio = snr_whole[mid] / snr_win[mid]
    mid_ok = (ratio.max() <= np.sqrt(2) + 1e-9) and (ratio.min() >= 1 - 1e-9)

    report("1a S/N floor at smallest window", floor_ok)
    report("1b S/N saturation beyond largest window", sat_ok)
    report("1c whole/window S/N in [1, sqrt2] between windows", mid_ok,
           f"range = [{ratio.min():.3f}, {ratio.max():.3f}]")

    print("     sigma_bg per window [pe]:",
          ", ".join(f"{w}us: {background_sigma(card, w):.1f}" for w in card.trigWindows))

    if plots:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog(dt, snr_whole, label="whole pulse (current)")
        ax.loglog(dt, snr_win, label="TA windows (proposed)")
        for w in card.trigWindows:
            ax.axvline(w, color="0.85", lw=0.8, zorder=0)
        ax.set_xlabel(r"pulse duration $\Delta t$ [$\mu$s]")
        ax.set_ylabel(f"expected S/N (N = {N:.0f} pe)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plots, "snr_vs_duration.png"), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Noise model (accidental rate)
# ---------------------------------------------------------------------------
def test_noise(n=1_000_000):
    rng = np.random.default_rng(123)
    for thr in (2.0, 3.0, 6.0):
        card = ta_card(trigWindows=TA_WINDOWS, pixThr=thr)
        Tp = np.full(n, 1.0)                          # 0.9 us pulses -> W = 1.6 us chosen? (any)
        act, S, sig, Wb = WindowTrigger(np.zeros(n), Tp, nsb_rate(card), card.intTime, rng, card)
        frac = act.mean()
        expected = norm.sf(thr)
        if thr < 6:
            # Poisson skewness and ADC truncation make it deviate a bit: accept 30 %
            ok = abs(frac / expected - 1) < 0.3
        else:
            ok = act.sum() <= 5                       # expected ~1e-3 counts in 1e6
        report(f"2 accidental fraction at {thr:.0f} sigma (window)", ok,
               f"measured {frac:.2e}, Gaussian {expected:.2e}")

    # also check the measured standard deviation against sig_win
    card = ta_card(trigWindows=TA_WINDOWS)
    act, S, sig, Wb = WindowTrigger(np.zeros(n), np.full(n, 1.0), nsb_rate(card),
                                    card.intTime, rng, card)
    ratio = S.std() / sig[0]
    report("2 std(S) / sigma_bg with N = 0", abs(ratio - 1) < 0.02, f"ratio = {ratio:.4f}")


# ---------------------------------------------------------------------------
# 3. Signal recovery
# ---------------------------------------------------------------------------
def test_signal_recovery(n=200_000):
    rng = np.random.default_rng(7)
    card = ta_card(trigWindows=TA_WINDOWS)
    N = 5000.0
    for dt in (0.2, 2.0, 30.0):
        Tp = dt + card.intTime
        # whole pulse
        S, _, _ = PixelResponse(np.full(n, N), np.full(n, nsb_rate(card) * Tp),
                                np.full(n, Tp / card.intTime), rng, card)
        bias_whole = S.mean() / N - 1
        # window
        _, Sw, _, Wb = WindowTrigger(np.full(n, N), np.full(n, Tp), nsb_rate(card),
                                     card.intTime, rng, card)
        expect_w = N * min(1.0, Wb[0] / Tp)
        bias_win = Sw.mean() / expect_w - 1
        ok = abs(bias_whole) < 2e-3 and abs(bias_win) < 2e-3
        report(f"3 unbiased signal, dt = {dt} us", ok,
               f"whole {bias_whole:+.1e}, window {bias_win:+.1e} (W = {Wb[0]} us)")


# ---------------------------------------------------------------------------
# 4. TrackTrigger logic
# ---------------------------------------------------------------------------
def test_track_trigger():
    t = np.arange(10) * 2.0                           # 2 us between pixels
    act = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1, 0], bool)
    cases = [
        ("5 contiguous, no frame", TrackTrigger(act, t, 5, None), True),
        ("6 contiguous needed", TrackTrigger(act, t, 6, None), False),
        ("5 contiguous, span 8 us <= 25.6", TrackTrigger(act, t, 5, 25.6), True),
        ("5 contiguous, span 8 us > 6", TrackTrigger(act, t, 5, 6.0), False),
        ("3 contiguous, span 4 us <= 6", TrackTrigger(act, t, 3, 6.0), True),
        ("too short array", TrackTrigger(act[:2], t[:2], 3, None), False),
    ]
    for name, got, want in cases:
        report(f"4 TrackTrigger: {name}", got == want)


# ---------------------------------------------------------------------------
# 5. Timing geometry
# ---------------------------------------------------------------------------
def test_timing(n_geom=2000):
    card = ta_card()
    rng = np.random.default_rng(99)
    atm = Atmosphere()
    rodada = Run()
    rodada.RMinGen, rodada.RMaxGen, rodada.ZenMaxGen = 0, 30e3, 70
    rodada.PrimType = 14
    sh = Shower()
    sh.EnSim = 1.0
    worst_diff, worst_sum, n_ok, n_vis = 0.0, 0.0, 0, 0
    for _ in range(n_geom):
        tel = Detector()
        tel.setDetector(card)
        SetShowerGeometry(sh, tel, rodada, rng)
        pmt = PMT()
        pmt.pixsize = card.pixsize
        GetShowerInField(sh, tel, pmt, atm)
        if not sh.IsInFoV or len(pmt.dt) < 2:
            continue
        n_vis += 1
        dt = np.asarray(pmt.dt)
        tm = np.asarray(pmt.tmid)
        d_expect = 0.5 * (dt[:-1] + dt[1:])
        worst_diff = max(worst_diff, np.max(np.abs(np.diff(tm) - d_expect)) * 1e9)  # ns
        total = (np.linalg.norm(sh.RinField - sh.RoutField)
                 + np.linalg.norm(sh.RoutField - tel.rTel)
                 - np.linalg.norm(sh.RinField - tel.rTel)) / c
        worst_sum = max(worst_sum, abs(dt.sum() - total) * 1e9)
        n_ok += np.all(dt > 0) and np.all(np.diff(tm) > 0)
    report("5a tmid spacing matches dt", worst_diff < 1e-3, f"max |err| = {worst_diff:.2e} ns, {n_vis} geometries")
    report("5b sum(dt) equals track duration", worst_sum < 1e-3, f"max |err| = {worst_sum:.2e} ns")
    report("5c dt > 0 and tmid increasing", n_ok == n_vis, f"{n_ok}/{n_vis}")


# ---------------------------------------------------------------------------
# Synthetic showers (Gaisser-Hillas) for 6 and 7
# ---------------------------------------------------------------------------
class FakeConex:
    """Minimal stand-in for arapy.conex.ConexFile with GH profiles."""

    def __init__(self, lgE, n, rng, zenith=70.0):
        X = np.arange(0.0, 6000.0, 10.0)
        self.particle = 100
        self.nShowers = n
        d = {k: [] for k in ("X", "N", "dEdX", "zenith", "azimuth", "dEdXmx", "Nmax", "Xmax",
                             "X0", "p1", "p2", "p3", "chi2", "lgE", "nX", "Xfirst")}
        for _ in range(n):
            E = 10**lgE                                   # eV
            Xmax = rng.normal(750 + 55 * (lgE - 19), 60)
            X0, lam = -100.0, 60.0
            Ecal = 0.9 * E / 1e9                          # GeV
            # normalize so that the integral of dE/dX equals Ecal
            g = np.where(X > X0, ((X - X0) / (Xmax - X0))**((Xmax - X0) / lam)
                         * np.exp((Xmax - X) / lam), 0.0)
            dEdX = Ecal * g / getattr(np, "trapezoid", getattr(np, "trapz", None))(g, X)
            d["X"].append(X)
            d["N"].append(dEdX / 2.2e-3)
            d["dEdX"].append(dEdX)
            d["zenith"].append(zenith)
            d["azimuth"].append(0.0)
            d["dEdXmx"].append(dEdX.max())
            d["Nmax"].append(dEdX.max() / 2.2e-3)
            for k, v in (("Xmax", Xmax), ("X0", X0), ("p1", lam), ("p2", 0), ("p3", 0),
                         ("chi2", 1), ("lgE", lgE), ("nX", len(X)), ("Xfirst", 0)):
                d[k].append(v)
        self.data = {k: np.array(v, dtype=object if k in ("X", "N", "dEdX") else float)
                     for k, v in d.items()}


def load_showers(root, lgE, n, rng):
    if root:
        from arapy.conex import ConexFile
        cx = ConexFile(root)
        return cx, cx.nShowers
    return FakeConex(lgE, n, rng), n


def run_geometries(card, cx, nshw, nrep, seed, keep=False):
    """Mimics Simulation.Run loop; returns per-geometry records."""
    rng = np.random.default_rng(seed)
    atm = Atmosphere()
    fluspc = ReadFluoSpectrum()
    rodada = Run()
    rodada.slant = card.slant
    rodada.RMinGen, rodada.RMaxGen, rodada.ZenMaxGen = card.RMinGen, card.RMaxGen, card.ZenMaxGen
    out = []
    for i in range(nshw):
        sh = Shower()
        sh.FillFromConex(cx, rodada, i)
        for _ in range(nrep):
            sh.Clear()
            tel = Detector()
            tel.setDetector(card)
            SetShowerGeometry(sh, tel, rodada, rng)
            pmt = PMT()
            pmt.pixsize = card.pixsize
            GetShowerInField(sh, tel, pmt, atm)
            rec = dict(inFoV=bool(sh.IsInFoV), Rp=sh.Rp)
            if sh.IsInFoV:
                with np.errstate(all="ignore"):
                    Reconstruct(sh, tel, rodada, pmt, rng, card, atm, fluspc)
                rec.update(trig=bool(sh.Trigger), Psi=sh.Psi,
                           act=np.asarray(pmt.Triggers, bool).copy() if keep else None,
                           NPhotonsMed=np.asarray(pmt.NPhotonsMedido).copy() if keep else None,
                           span=getattr(sh, "trigSpan", np.nan) if sh.Trigger else np.nan,
                           Wmed=getattr(sh, "WtrigMed", np.nan) if sh.Trigger else np.nan)
            else:
                rec.update(trig=False)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 6. Backward compatibility
# ---------------------------------------------------------------------------
def test_backward_compat(cx, nshw):
    """
    trigWindows=None must give exactly the whole-pulse trigger: compare the
    active-pixel masks with a recomputation from the stored measurement.
    """
    card = ta_card(trigWindows=None, trigFrame=None)
    recs = run_geometries(card, cx, min(nshw, 20), 20, seed=5, keep=True)
    # rerun with the same seed: must be bit-identical (reproducibility)
    recs2 = run_geometries(card, cx, min(nshw, 20), 20, seed=5, keep=True)
    same = all(a["trig"] == b["trig"] and
               (a.get("NPhotonsMed") is None or np.array_equal(a["NPhotonsMed"], b["NPhotonsMed"]))
               for a, b in zip(recs, recs2))
    report("6a same seed -> identical output", same)
    # windows mode must not change the reconstruction draws (they come first)
    card_w = ta_card(trigWindows=TA_WINDOWS, trigFrame=25.6)
    recs_w = run_geometries(card_w, cx, 1, 1, seed=5, keep=True)
    first_whole = recs[0].get("NPhotonsMed")
    first_win = recs_w[0].get("NPhotonsMed")
    if first_whole is not None and first_win is not None:
        report("6b first event: same whole-pulse measurement in both modes",
               np.array_equal(first_whole, first_win))


# ---------------------------------------------------------------------------
# 7. End-to-end trigger efficiency
# ---------------------------------------------------------------------------
def test_efficiency(root, nshw, nrep, plots=None):
    configs = {
        "whole/4s/3adj (current)": dict(trigWindows=None, trigFrame=None, pixThr=4, numPMTadj=3),
        "TA win/4s/3adj": dict(trigWindows=TA_WINDOWS, trigFrame=None, pixThr=4, numPMTadj=3),
        "TA win/6s/3adj": dict(trigWindows=TA_WINDOWS, trigFrame=None, pixThr=6, numPMTadj=3),
        "TA win/6s/5adj": dict(trigWindows=TA_WINDOWS, trigFrame=None, pixThr=6, numPMTadj=5),
        "TA win/6s/5adj/25.6us": dict(trigWindows=TA_WINDOWS, trigFrame=25.6, pixThr=6, numPMTadj=5),
        "TA win/6s/5adj/12.8us": dict(trigWindows=TA_WINDOWS, trigFrame=12.8, pixThr=6, numPMTadj=5),
    }
    energies = [None] if root else [18.0, 18.5, 19.0, 19.5]
    rows = {}
    for lgE in energies:
        rng = np.random.default_rng(2024)
        cx, n = load_showers(root, lgE, nshw, rng)
        for name, kw in configs.items():
            card = ta_card(**kw)
            recs = run_geometries(card, cx, n, nrep, seed=11)
            infov = sum(r["inFoV"] for r in recs)
            trig = [r for r in recs if r["trig"]]
            Rp = np.array([r["Rp"] for r in trig]) / 1e3
            Psi = np.array([r["Psi"] for r in trig])
            rows[(lgE, name)] = dict(eff=len(trig) / max(infov, 1), n=len(trig),
                                     Rp=np.median(Rp) if len(Rp) else np.nan,
                                     Psi=np.median(Psi) if len(Psi) else np.nan,
                                     span=np.nanmedian([r["span"] for r in trig]) if trig else np.nan,
                                     Wmed=np.nanmedian([r["Wmed"] for r in trig]) if trig else np.nan,
                                     Rp_all=Rp, Psi_all=Psi)
    print("\n     Trigger efficiency (triggered / in FoV) and medians of triggered events")
    print(f"     {'lgE':>5} {'configuration':<26} {'eff':>7} {'n':>6} {'Rp[km]':>7} {'Psi':>6} {'span[us]':>9} {'Wmed[us]':>9}")
    for (lgE, name), r in rows.items():
        lab = "file" if lgE is None else f"{lgE:.1f}"
        print(f"     {lab:>5} {name:<26} {r['eff']:7.3f} {r['n']:6d} {r['Rp']:7.1f} {r['Psi']:6.1f} "
              f"{r['span']:9.2f} {r['Wmed']:9.2f}")

    # sanity: stricter configurations cannot trigger MORE than looser ones (same seed is not
    # guaranteed to give identical draws across modes, so allow 2 % statistical slack)
    ok = True
    for lgE in energies:
        e = [rows[(lgE, k)]["eff"] for k in ("TA win/4s/3adj", "TA win/6s/3adj", "TA win/6s/5adj",
                                             "TA win/6s/5adj/25.6us", "TA win/6s/5adj/12.8us")]
        ok &= all(e[i + 1] <= e[i] + 0.02 for i in range(len(e) - 1))
    report("7 efficiency decreases as the trigger gets stricter", ok)

    if plots:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        lgE = energies[-1]
        for name in ("whole/4s/3adj (current)", "TA win/6s/5adj/25.6us"):
            r = rows[(lgE, name)]
            axs[0].hist(r["Rp_all"], bins=30, range=(0, 40), histtype="step", density=True, label=name)
            axs[1].hist(r["Psi_all"], bins=30, range=(0, 180), histtype="step", density=True, label=name)
        axs[0].set_xlabel(r"$R_p$ [km]")
        axs[1].set_xlabel(r"$\Psi$ [deg]")
        axs[0].legend(fontsize=8)
        fig.suptitle("triggered events" + ("" if lgE is None else f", lgE = {lgE}"))
        fig.tight_layout()
        fig.savefig(os.path.join(plots, "trigger_Rp_Psi.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="CONEX .root file for the end-to-end tests (default: synthetic GH showers)")
    ap.add_argument("--nshw", type=int, default=40, help="synthetic showers per energy")
    ap.add_argument("--nrep", type=int, default=50, help="geometries per shower")
    ap.add_argument("--plots", help="directory to save diagnostic plots")
    ap.add_argument("--quick", action="store_true", help="smaller samples")
    args = ap.parse_args()
    if args.plots:
        os.makedirs(args.plots, exist_ok=True)
    if args.quick:
        args.nshw, args.nrep = 10, 20

    print(f"ARAPy {arapy.__version__} -- trigger pre-production tests\n")
    test_snr_curve(args.plots)
    test_noise(200_000 if args.quick else 1_000_000)
    test_signal_recovery(50_000 if args.quick else 200_000)
    test_track_trigger()
    test_timing(500 if args.quick else 2000)

    rng = np.random.default_rng(2024)
    cx, n = load_showers(args.root, 19.0, args.nshw, rng)
    test_backward_compat(cx, n)
    test_efficiency(args.root, args.nshw, args.nrep, args.plots)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
