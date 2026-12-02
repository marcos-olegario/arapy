"""
Detector response and longitudinal-profile reconstruction: physical
signal (fluorescence), electronics noise, trigger and Gaisser-Hillas fit.
"""

import warnings

import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad

from .utils import d2rad, rad2d, GaisserHillas, c
from .fluorescence import FluorescenceNpeKakimoto


def PixelResponse(npe_signal, npe_bg, n_bins, rng, datacard):
    """
    Measured signal of each pixel, integrated over its pulse.

    npe_signal : expected total signal photoelectrons per pixel
    npe_bg     : expected background photoelectrons in the window
    n_bins     : number of intTime bins summed (window / intTime)

    Exactly 3 random draws of size nPMT are made, so the number of draws
    does not depend on the window (paired comparisons with a fixed seed).

    Returns (NPhotonsMed, sigPe, noiseThr) [pe].
    """
    VG, gainADC, sigADC = datacard.VG, datacard.gainADC, datacard.sigADC

    npe_signal = np.asarray(npe_signal, dtype=float)
    npe_bg = np.asarray(npe_bg, dtype=float) * np.ones_like(npe_signal)
    n_bins = np.asarray(n_bins, dtype=float) * np.ones_like(npe_signal)

    # ADC noise: independent in each bin -> variances add
    var_adc = n_bins * (sigADC * gainADC)**2            # [pe^2]

    # Background standard deviation (Poisson + gain + ADC), for the trigger
    noiseThr = np.sqrt(npe_bg * (1 + VG) + var_adc)

    # Poisson photoemission + PMT gain fluctuations (Prado Jr. et al. 2005)
    nPe = rng.poisson(lam=npe_signal + npe_bg).astype(float)
    nPe += rng.normal(loc=0.0, scale=np.sqrt(nPe * VG))
    noiseGaussADC = rng.normal(loc=0.0, scale=sigADC * np.sqrt(n_bins))

    # Baseline subtraction and digitization
    adc = (nPe - npe_bg) / gainADC
    digitalSignal = np.trunc(adc + noiseGaussADC)
    NPhotonsMed = digitalSignal * gainADC

    # Expected uncertainty, estimated from the measured signal
    sigPe = np.sqrt(np.clip(NPhotonsMed + npe_bg, 0, None) * (1 + VG) + var_adc)

    return NPhotonsMed, sigPe, noiseThr

def WindowTrigger(npe_signal, Tpulse, nsbRate, intTime, rng, datacard):
    """
    Pixel trigger with sliding sums of fixed width (TA SDF; Tameda et al.
    2009, Abu-Zayyad et al. 2013).

    npe_signal : (nPMT,) expected total signal photoelectrons per pixel [pe]
    Tpulse     : (nPMT,) effective pulse duration, TimeSeen + intTime [us]
    nsbRate    : scalar, night-sky background rate of one pixel [pe/us]
    intTime    : scalar, FADC bin [us]

    A window of width W, at its best position, contains the fraction
    min(1, W/Tpulse) of the pulse and the background b*W. For each pixel
    the window of highest EXPECTED S/N is chosen and the measured signal
    in that window is sampled with PixelResponse (3 draws of size nPMT,
    independently of the number of windows).

    Returns (pixelsAct, S_win, sig_win, W_best):
        pixelsAct (nPMT,) bool, S_win (nPMT,) pe, sig_win (nPMT,) pe,
        W_best (nPMT,) us.
    """
    W = np.asarray(datacard.trigWindows, dtype=float)           # (nW,)       us
    # fShare: only the brightest PMT of the 2D camera enters the trigger
    N = datacard.fShare * np.asarray(npe_signal, dtype=float)[:, None]   # (nPMT, 1)   pe
    Tp = np.asarray(Tpulse, dtype=float)[:, None]               # (nPMT, 1)   us

    frac = np.minimum(1.0, W[None, :] / Tp)                     # (nPMT, nW)  fraction of the pulse in the window
    mu_sig = N * frac                                           # (nPMT, nW)  pe
    mu_bg = nsbRate * W[None, :]                                # (1, nW)     pe
    nb = W[None, :] / intTime                                   # (1, nW)     FADC bins per window

    sig_bg = np.sqrt(mu_bg * (1 + datacard.VG)
                     + nb * (datacard.sigADC * datacard.gainADC)**2)   # (1, nW) pe

    snr_exp = mu_sig / sig_bg                                   # (nPMT, nW)
    k = np.argmax(snr_exp, axis=1)                              # (nPMT,)     best window index
    idx = np.arange(len(k))

    mu_sig_k = mu_sig[idx, k]                                   # (nPMT,) pe
    mu_bg_k = mu_bg[0, k]                                       # (nPMT,) pe
    nb_k = nb[0, k]                                             # (nPMT,)

    S_win, _, sig_win = PixelResponse(mu_sig_k, mu_bg_k, nb_k, rng, datacard)

    pixelsAct = (S_win > 0) & (S_win > datacard.pixThr * sig_win)
    return pixelsAct, S_win, sig_win, W[k]


def TrackTrigger(pixelsAct, tmid_us, nAdj, frame=None):
    """
    Second-level (track) trigger: True if there are nAdj consecutive
    active pixels whose pulse centers arrive within `frame` [us]
    (frame=None: topology only). tmid_us must increase along the track.
    """
    pixelsAct = np.asarray(pixelsAct, dtype=bool)
    tmid_us = np.asarray(tmid_us, dtype=float)
    n = len(pixelsAct)
    for i in range(n - nAdj + 1):
        if np.all(pixelsAct[i:i+nAdj]):
            if frame is None or (tmid_us[i+nAdj-1] - tmid_us[i]) <= frame:
                return True
    return False


def Reconstruct(chuveiro, telescopio, rodada, pmt, rng, datacard, atm, fluspc):
    """
    Simulate the detector response and reconstruct the longitudinal profile.

    Steps:

    1. interpolate the CONEX profile (dE/dX and N) at the depths seen
       by each pixel;
    2. compute the fluorescence photoelectrons (FluorescenceNpeKakimoto);
    3. sample the photoelectrons of each pixel from signal + background
       (Poisson + PMT gain fluctuations), subtract the mean background,
       digitize, and apply the pixel trigger (integrated signal above 
       pixThr sigma of the integrated background) and the topological 
       event trigger;
    4. if triggered: convert the signal into a profile (dE/dX) and fit
       Gaisser-Hillas, with per-pixel uncertainties from photoelectron
       statistics, and obtain the calorimetric energy via analytic
       integration of the fit.

    Fills the Shower object with the result (Trigger, NmaxGH, XmaxGH,
    EcalEeV, E0EeV, ...) and the PMT object with the per-pixel signals.
    """
    # First of all check whether the shower is in the FoV:
    if not chuveiro.IsInFoV:
        return

    # Build an interpolation of the profile values (CONEX depths are
    # already in slant depth, see Shower.FillFromConex):
    slantdepth = np.asarray(pmt.slantdepth)
    pmtdEdX = np.interp(slantdepth, chuveiro.depthMid, chuveiro.EnDeposit)
    pmtNpart = np.interp(slantdepth, chuveiro.depth, chuveiro.LongProf)

    # If a PMT looks at a depth before the cascade starts or after it ends,
    # make sure no particles are wrongly extrapolated:
    pmtdEdX[slantdepth < chuveiro.depthMid[0]] = 0.0
    pmtdEdX[slantdepth > chuveiro.depthMid[-1]] = 0.0
    pmtNpart[slantdepth < chuveiro.depth[0]] = 0.0
    pmtNpart[slantdepth > chuveiro.depth[-1]] = 0.0

    pmt.dEdX = pmtdEdX.tolist()
    pmt.Npart = pmtNpart.tolist()

    # --- Photoelectrons in the detector: ---
    NpeFluo = FluorescenceNpeKakimoto(telescopio, pmt, rng, atm, fluspc)
    pmt.NphFluo = NpeFluo

    # The telescope sees only the fluorescence signal
    NPhotoelectronsVis = NpeFluo

    if telescopio.nPMT == 0:
        chuveiro.Trigger = False

    # --- Pixel response (signal integrated over the pulse) ---
    # A pulse of duration TimeSeen starting at a random phase of the
    # intTime binning touches on average TimeSeen/intTime + 1 bins,
    # so the integration window is Tint = TimeSeen + intTime.
    Tint = np.asarray(pmt.TimeSeen, dtype=float) + telescopio.intTime   # us
    nBins = Tint / telescopio.intTime

    # Night-sky background rate of one pixel [pe/us] times the window
    # flux_NSB [photons/(m^2 deg^2 us)] * [m^2] * [deg^2] * efficiency
    if datacard.nsbRatePe is not None:
        nsbRate = float(datacard.nsbRatePe)          # measured pe rate (TA: 9 pe / 100 ns)
    else:
        nsbRate = datacard.nsbFlux * telescopio.mirrorArea * pmt.pixsize**2 * telescopio.telEff
    npeBG = nsbRate * Tint
    pmt.nsbRate = nsbRate

    NPhotonsMed, sigPe, noiseThr = PixelResponse(NPhotoelectronsVis, npeBG, nBins, rng, datacard)
    pmt.Tint = Tint.tolist()

    # Pixel trigger. The whole-pulse measurement above (NPhotonsMed) is
    # always the one used in the reconstruction; the trigger decides only
    # WHICH pixels are active.
    # Returns a boolean array: True where activated, False where it is noise
    if datacard.trigWindows is None:
        # whole pulse: integrated signal above pixThr sigma of the integrated background
        if datacard.fShare == 1.0:
            pixelsAct = (NPhotonsMed > 0) & (NPhotonsMed > datacard.pixThr * noiseThr)
        else:
            # brightest PMT only: its own measurement of fShare x the signal
            S_tr, _, thr_tr = PixelResponse(datacard.fShare * np.asarray(NPhotoelectronsVis),
                                            npeBG, nBins, rng, datacard)
            pixelsAct = (S_tr > 0) & (S_tr > datacard.pixThr * thr_tr)
        Wbest = Tint
    else:
        # TA SDF: best of a set of fixed-width sliding sums
        pixelsAct, _, _, Wbest = WindowTrigger(NPhotoelectronsVis, Tint, nsbRate,
                                               telescopio.intTime, rng, datacard)
    pmt.Wtrig = np.asarray(Wbest, dtype=float).tolist()

    ###############################
    # Event trigger (topology)
    ###############################

    ## Condition 1: at least numPMTact activated pixels in total
    n_ativados = np.sum(pixelsAct)

    telescopio.n_ativados = n_ativados

    ## Condition 2: at least numPMTadj adjacent ones
    ##              (within one trigger frame, if trigFrame is set)
    tmid_us = 1e6 * np.asarray(pmt.tmid, dtype=float)
    tem_adjacentes = TrackTrigger(pixelsAct, tmid_us, datacard.numPMTadj, datacard.trigFrame)

    telescopio.tem_adjacentes = int(tem_adjacentes)

    TriggerEvent = (n_ativados >= datacard.numPMTact) and tem_adjacentes
    if TriggerEvent:
        chuveiro.Trigger = True
        telescopio.nPMTtr = int(n_ativados)
    else:
        chuveiro.Trigger = False

    # Store results
    pmt.NPhotonsMedido = NPhotonsMed.tolist()
    pmt.SigmaMedido = sigPe.tolist()
    pmt.Triggers = pixelsAct.tolist()

    # --- Reconstructing the signal ---
    if chuveiro.Trigger:
        triggerMask = np.array(pmt.Triggers)

        ## Shower kinematics after the trigger:
        r_trig = np.array(pmt.r)[triggerMask]   # triggered PMTs only

        v_in  = r_trig[0]   # vector to the shallowest point (highest elevation)
        v_out = r_trig[-1]    # vector to the deepest point (lowest elevation)

        # Angle between the two extreme vectors
        cos_path = np.dot(v_in, v_out) / (np.linalg.norm(v_in) * np.linalg.norm(v_out))
        cos_path = np.clip(cos_path, -1.0, 1.0)
        path_rad = np.arccos(cos_path)
        path_deg = rad2d(path_rad)

        camivisto  = np.linalg.norm(v_in - v_out)                                              # meters
        tempovisto = ((camivisto + np.linalg.norm(v_out) - np.linalg.norm(v_in)) / c) * 1e6    # us 
        speed      = path_deg / tempovisto             # degrees/us
        speed_rad  = path_rad / tempovisto             # rad/us

        # Overwrite the values computed in GetShowerInField (which used all PMTs)
        chuveiro.pathlength   = path_deg
        chuveiro.speed        = speed
        chuveiro.speedrad     = speed_rad
        chuveiro.time         = tempovisto

        # Trigger diagnostics: arrival-time span of the triggered pixels and
        # median width of the trigger window they used
        tmid_trig = 1e6 * np.asarray(pmt.tmid, dtype=float)[triggerMask]
        chuveiro.trigSpan = float(tmid_trig[-1] - tmid_trig[0])          # us
        chuveiro.WtrigMed = float(np.median(np.asarray(pmt.Wtrig)[triggerMask]))  # us
        chuveiro.firstPMTelev = np.array(pmt.elev)[triggerMask][0]
        chuveiro.lastPMTelev  = np.array(pmt.elev)[triggerMask][-1]

        # Signal reconstruction
        depthVis = np.array(pmt.depth)[triggerMask] / np.cos(d2rad(chuveiro.ZenAng)) # slant
        signalMed = np.array(pmt.NPhotonsMedido)[triggerMask]
        sigmaMed = np.array(pmt.SigmaMedido)[triggerMask]
        factors = np.array(pmt.factor)[triggerMask]
        timeMed = np.array(pmt.TimeSeen)[triggerMask]

        # Conversion of the measured signal into a profile proportional
        # to dE/dX, ready for the GH fit.
        fitProf = signalMed / factors
        fitErr = sigmaMed / factors

        # signalMed is the TOTAL integrated signal of each pixel [pe].
        #   *SignalPe   : TOTAL photoelectrons [pe] -- the quantity the
        #                 experiments publish (TA "Npe/degree",
        #                 Abu-Zayyad et al. 2013, Sec. 3).
        #   *Signal     : (legacy) photoelectrons in ONE intTime window,
        #                 signal x min(1, intTime/TimeSeen).
        #   *SignalPeUs : (legacy) window signal x TimeSeen [pe.us].
        sigWindow = signalMed * np.minimum(1.0, telescopio.intTime / timeMed)

        chuveiro.SumSignalPe   = np.sum(signalMed)
        chuveiro.SumSignal     = np.sum(sigWindow)
        chuveiro.SumSignalPeUs = np.sum(sigWindow * timeMed)

        chuveiro.AveSignalPe   = np.mean(signalMed)
        chuveiro.AveSignal     = np.mean(sigWindow)
        chuveiro.AveSignalPeUs = np.mean(sigWindow * timeMed)

        chuveiro.DepHiEle = depthVis[0] # Depth of Highest Elevation Hit
        chuveiro.DepLoEle = depthVis[-1] # Depth of Lowest Elevation Hit
        chuveiro.ShowerSize = abs(depthVis[-1] - depthVis[0])

        chuveiro.ProfMed = fitProf
        chuveiro.ProfErr = fitErr
        chuveiro.DepthMed = depthVis

        if len(fitProf) >= datacard.numPMTtrig:

            # Gaisser-Hillas with the lambda of the datacard
            lam = datacard.lambdaGH

            def GH(X, nmax, xmax, x0):
                return GaisserHillas(X, nmax, xmax, x0, lam)

            freeX0 = datacard.x0 is None

            # Estimated error: photoelectron statistics of each pixel
            # (signal + background, sigma^2 = n_pe * (1 + VG) + ADC noise)
            # propagated to the profile scale.
            estimErrors = fitErr

            # Initial guesses
            idx_max = np.argmax(fitProf)
            NmaxTry = fitProf[idx_max]
            XmaxTry = depthVis[idx_max] if depthVis[idx_max] < 2200 else 750

            if freeX0:
                X0Try = 40.0 if telescopio.IsHIRESI else -60.0 # Logic kept from the original
                limits = (
                    [0, 680 if telescopio.IsHIRESI else 0, -600],                           # Min [nmax, xmax, x0]
                    [np.inf, 900 if telescopio.IsHIRESI else 2200, min(XmaxTry-10, 300)]    # Max [nmax, xmax, x0]
                )
                # Clamping: force the initial guesses inside the SciPy bounds
                # The 0.1 factor keeps the value away from the exact edge
                X0Try = np.clip(X0Try, limits[0][2] + 0.1, limits[1][2] - 0.1)

            else:
                limits = (
                    [0, 0],             # Min [nmax, xmax]
                    [np.inf, 2200]      # Max [nmax, xmax]
                )

            # Clamping: force the initial guesses inside the SciPy bounds
            # The 0.1 factor keeps the value away from the exact edge
            XmaxTry = np.clip(XmaxTry, limits[0][1] + 0.1, limits[1][1] - 0.1)

            # Chi-square minimization (equivalent to MINUIT)
            try:
                if freeX0:
                    paramsOpt, cov = curve_fit(
                        GH,
                        depthVis,
                        fitProf,
                        p0=[NmaxTry, XmaxTry, X0Try],
                        sigma=estimErrors,
                        absolute_sigma=True,
                        bounds=limits,
                        maxfev=10000
                    )
                    NmaxFit, XmaxFit, X0Fit = paramsOpt
                else:
                    X0Fit = datacard.x0

                    def GaisserHillas2Params(depth, nmax, xmax):
                        return GH(depth, nmax, xmax, X0Fit)

                    paramsOpt, cov = curve_fit(
                        GaisserHillas2Params,
                        depthVis,
                        fitProf,
                        p0=[NmaxTry, XmaxTry],
                        sigma=estimErrors,
                        absolute_sigma=True,
                        bounds=limits,
                        maxfev=10000
                    )
                    NmaxFit, XmaxFit = paramsOpt

                # Manual computation of the chi-square
                TheoProf = GH(depthVis, NmaxFit, XmaxFit, X0Fit)
                chisq = np.sum(((fitProf - TheoProf) / estimErrors) ** 2)
                ndof = len(fitProf) - len(paramsOpt)

                ########################################################################
                # HIRESI prescription: double fit with Xmax fixed on a grid
                # (only with free X0)
                if telescopio.IsHIRESI and freeX0:
                    chisq_tries = []
                    params_tries = []

                    # Base index for the 35 g/cm^2 grid starting at 680
                    base_k = int((XmaxFit - 680) / 35) if XmaxFit >= 680 else 0

                    for k in range(2):
                        fixed_xmax = 680 + 35 * (base_k + k)

                        # Closure (wrapper) to fix Xmax and expose only nmax and x0 to curve_fit
                        def GH_fixed_xmax(X, nmax, x0):
                            return GH(X, nmax, fixed_xmax, x0)

                        bounds_fixed = (
                            [0, -200],      # Lower bounds for [nmax, x0]
                            [np.inf, 200]   # Upper bounds for [nmax, x0]
                        )

                        try:
                            paramsOpt_fixed, _ = curve_fit(
                                GH_fixed_xmax,
                                depthVis,
                                fitProf,
                                p0=[NmaxFit, X0Fit], # Start from the best values of the free fit
                                sigma=estimErrors,
                                absolute_sigma=True,
                                bounds=bounds_fixed,
                                maxfev=10000
                            )

                            nmax_f, x0_f = paramsOpt_fixed

                            # Recompute the chi-square for the constrained fit
                            TheoProf_fixed = GH(depthVis, nmax_f, fixed_xmax, x0_f)
                            chisq_fixed = np.sum(((fitProf - TheoProf_fixed) / estimErrors) ** 2)

                            chisq_tries.append(chisq_fixed)
                            params_tries.append((nmax_f, fixed_xmax, x0_f))

                        except Exception:
                            # If the fit fails for this grid bin, penalize heavily
                            chisq_tries.append(np.inf)
                            params_tries.append((None, None, None))

                    # Select the best fit following the original heuristic
                    best_fit_idx = 0
                    if chisq_tries[1] < chisq_tries[0] and params_tries[1][1] < 900:
                        best_fit_idx = 1

                    # If at least one of the fits converged, update the final parameters
                    if chisq_tries[best_fit_idx] != np.inf:
                        NmaxFit, XmaxFit, X0Fit = params_tries[best_fit_idx]
                        chisq = chisq_tries[best_fit_idx]

                        # With Xmax fixed we lose one degree of freedom in the fit
                        ndof = len(fitProf) - 2

                ########################################################################

                chisq_ndof = chisq / ndof if ndof > 0 else 9999.0

                XmaxErr = (XmaxFit - chuveiro.XmaxSim) / chuveiro.XmaxSim
                NmaxErr = (NmaxFit - chuveiro.dEdXMaxSim) / chuveiro.dEdXMaxSim

                chuveiro.FitGH = True
                chuveiro.NmaxGH = NmaxFit
                chuveiro.XmaxGH = XmaxFit
                chuveiro.X0GH = X0Fit
                chuveiro.ChisqGH = chisq
                chuveiro.NdofGH = ndof
                chuveiro.ChisqNdofGH = chisq_ndof
                chuveiro.XmaxErr = XmaxErr
                chuveiro.NmaxErr = NmaxErr

                if depthVis[0] < XmaxFit < depthVis[-1]:
                    chuveiro.XmaxVis = True
                else:
                    chuveiro.XmaxVis = False

                # Analytic integration (calorimetric energy)
                LimInferior = max(0.0, chuveiro.X0GH)
                try:
                    areaIntegral, _ = quad(
                        GH,
                        LimInferior,
                        10000.0,
                        args=(NmaxFit, XmaxFit, chuveiro.X0GH),
                        limit=100
                    )
                except Exception as e:
                    warnings.warn(f"Integration of the GH fit failed: {e}")
                    areaIntegral = 0.0

                if areaIntegral > 0:

                    EcalEeV = areaIntegral/1e9
                    E0EeV = datacard.missEnergyFunc(EcalEeV)
                    
                else:
                    # Protection against negative/complex energies in bad fits
                    EcalEeV = 0.0
                    E0EeV = 0.0

                # Relative energy errors:
                E0err_GH = (E0EeV - chuveiro.EnSim) / chuveiro.EnSim
                E0rat_GH = E0EeV / chuveiro.EnSim

                chuveiro.EcalEeV = EcalEeV
                chuveiro.E0EeV = E0EeV
                chuveiro.UsdPointsGH = len(fitProf)
                chuveiro.E0err_GH = E0err_GH
                chuveiro.E0rat_GH = E0rat_GH

            except Exception as e:
                # If the fit does not converge (typical of very noisy events)
                warnings.warn(
                    f"GH fit failed ({e}); initial guesses: "
                    f"Nmax={NmaxTry} (CONEX {chuveiro.dEdXMaxSim}), "
                    f"Xmax={XmaxTry} (CONEX {chuveiro.XmaxSim})"
                )
                chuveiro.FitGH = False

        else:
            chuveiro.FitGH = False
            chuveiro.ChisqNdofGH = 9999.0
