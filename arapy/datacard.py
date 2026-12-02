"""
DataCard: configuration of a simulation run (input files, detector
geometry, aerosol atmosphere, trigger and output).
"""

import numpy as np

def missing_energy(EcalEeV):
    """
    Missing-energy correction from Abbasi et al. (2023).

    Parameters
    ----------
    EcalEeV : float or array-like
        Calorimetric energy in EeV.

    Returns
    -------
    float or ndarray
        E0 in EeV
    """

    # Missing-energy correction (Abbasi et al. 2023)
    EcalE0 = -0.5717 + 0.1416 * np.log10(EcalEeV*1e18) - 0.003328 * (np.log10(EcalEeV*1e18))**2
    E0EeV = EcalEeV/EcalE0

    return E0EeV

class DataCard:
    """
    Simulation configuration parameters.

    Parameters
    ----------
    files : list of str
        List of CONEX (.root) input files.
    save_hdf5 : bool
        If True, every surviving event is written to `output_file`
        (HDF5). Independently of this flag, the accumulated arrays are
        always available in Simulation.out after the run.
    output_file : str
        Name of the HDF5 output file (overwritten at the start of each
        run when save_hdf5 is True).
    verbose : int
        Progress reporting (0 none, 1 live progress bar,
        2 single progress bar printed after each file).
    nRep : int
        Number of geometries drawn per shower.
    nMax : int or None
        Maximum number of simulated showers (None = no limit).
    slant : bool
        True if the CONEX profile is in slant depth.
    IsHIRESI : bool
        Use the HiRes-I fit prescription (Xmax bounds and fixed-Xmax grid
        refit, only with free X0).


    Other Parameters
    ----------------
    Xtel, Ytel, Ztel : float
        Telescope position coordinates [m]. Ztel is also used as the
        default reference height HALZ.

    MaxDist : float
        Maximum signal propagation distance [m].

    RMinGen, RMaxGen : float
        Minimum and maximum distances from the telescope axis for
        shower core generation [m].

    ZenMinGen, ZenMaxGen : float
        Minimum and maximum generated zenith angles [degrees].

    ZenFixed : float or None
        Fixed zenith angle [deg] for the geometry sample; azimuth 
        remains random.
        
    ElevMin, ElevMax : float
        Minimum and maximum elevation angles defining the telescope
        field of view [degrees].

    AziMin, AziMax : float
        Minimum and maximum azimuth angles defining the telescope
        field of view [degrees].

    HAL : float or None
        Horizontal aerosol attenuation length [m] at the reference
        height HALZ. If provided, HALAtSea is calculated using HALZ
        and AScaH. Mutually exclusive with HALAtSea.

    HALZ : float or None
        Reference height for HAL [m]. Defaults to Ztel if None.

    AScaH : float
        Aerosol scale height h_M [m]. Used to calculate HALAtSea
        when HAL is provided.

    HALAtSea : float or None
        Aerosol attenuation length at sea level [m]. If provided,
        this value is used directly. Alternatively, it is calculated
        from HAL, HALZ and AScaH as:

            HALAtSea = HAL * exp(-HALZ / AScaH)

        If neither HAL nor HALAtSea is provided, defaults to 14000 m.
        HAL and HALAtSea cannot be provided simultaneously.

    mirrorArea : float
        Telescope mirror area [m^2].

    telEff : float
        Total optical efficiency (dimensionless).

    intTime : float
        Integration time window [us].

    numPMTact : int
        Minimum number of activated pixels required for the trigger.

    numPMTadj : int
        Minimum number of adjacent activated pixels required for
        the trigger.

    numPMTtrig : int
        Minimum number of points required for the Gaisser-Hillas fit.

    pixThr : float
        Pixel trigger threshold, expressed in standard deviations
        of the background integrated over the same interval as the
        signal (the whole pulse if trigWindows is None, otherwise the
        chosen sliding window). TA FD first-level trigger: 6
        (Tameda et al. 2009).

    trigWindows : sequence of float or None
        Widths [us] of the sliding sums used by the pixel trigger.
        For each pixel, the window of highest expected S/N is used.
        TA SDF: (0.8, 1.6, 3.2, 6.4, 12.8) (Abu-Zayyad et al. 2013).
        None integrates the signal over the whole pulse.

    trigFrame : float or None
        Trigger frame [us]: the numPMTadj consecutive active pixels
        must arrive within this interval. TA: 25.6 (consecutive frames
        overlap by 12.8). None applies no timing requirement.

    x0 : float or None
        Fixed X0 parameter in the Gaisser-Hillas fit [g/cm^2].
        None allows X0 to be fitted freely.

    lambdaGH : float
        Fixed lambda parameter of the Gaisser-Hillas function
        [g/cm^2].

    pixsize : float
        Angular size of each camera pixel [degrees].

    seed : int or None
        Random number generator seed. None uses a non-fixed seed.

    nsbFlux : float
        Night-sky background photon flux
        [photons / (m^2 deg^2 us)].

    VG : float
        Relative variance of the single-photoelectron gain.

    gainADC : float
        Conversion factor in photoelectrons per ADC count.

    sigADC : float
        ADC electronic noise per time bin [ADC counts].

    missEnergyFunc : callable
        Function used to correct the calorimetric energy for missing
        energy. Must accept the calorimetric energy in EeV and return
        the corrected energy in EeV.

    nsbRatePe : float or None
        Night-sky background rate of one pixel in photoelectrons per
        microsecond. When given, it replaces
        nsbFlux * mirrorArea * pixsize^2 * telEff. TA FD: 9 pe per
        100 ns (Abu-Zayyad et al. 2013), i.e. 90.

    fShare : float
        Fraction of the light of a track segment that falls on the
        brightest PMT of a 2D camera. It multiplies the signal used by
        the pixel trigger only; the total integrated signal (and the
        reconstructed profile) is unchanged. 1 reproduces the 1D camera.
    """

    def __init__(self,
                files,
                save_hdf5 = False,
                output_file = 'arapy_output.h5',
                verbose = 1,
                nRep = 1,                       # number of repetitions for the same shower
                nMax = None,
                slant = True,
                IsHIRESI = False,
                Xtel = 0,
                Ytel = 0,
                Ztel = 1.597e3,
                MaxDist = 40e3,
                RMinGen = 0,
                RMaxGen = 35e3,
                ZenMinGen = 0,
                ZenMaxGen = 60,
                ZenFixed = None,                # if set: fixed zenith [deg], random azimuth
                ElevMin = 3,
                ElevMax = 31,
                AziMin = 0,
                AziMax = 360,
                HAL = None,
                HALZ = None,                    # default: telescope height
                AScaH = 1200,                   # h_M
                HALAtSea = None,                # l_M  if None: HAL*np.exp(-HALZ/AScaH)
                mirrorArea = 5.1,
                telEff = 0.2,
                intTime = 0.1,                  # microseconds
                numPMTact = 5,                  # Trigger condition
                numPMTadj = 3,                  # Trigger condition
                numPMTtrig = 3,                 # Rec. condition
                pixThr = 4.0,                   # pixel trigger threshold [sigma] (TA: 6)
                trigWindows = None,             # [us] sliding sums (TA: (0.8, 1.6, 3.2, 6.4, 12.8)); None: whole pulse
                trigFrame = None,               # [us] trigger frame (TA: 25.6); None: no timing requirement
                x0 = -100,
                lambdaGH = 70,
                pixsize = 1,
                seed = None,
                nsbFlux = 200.0,               # night-sky background [photons / (m^2 deg^2 us)]
                VG = 0.4,                      # relative variance of the single-photoelectron gain
                gainADC = 0.8,                 # photoelectrons per ADC count
                sigADC = np.sqrt(3.3),         # ADC noise per time bin [ADC counts]
                missEnergyFunc = missing_energy, # Function used to correct for missing energy
                nsbRatePe = None,              # [pe/us per pixel]; overrides nsbFlux (TA: 90 = 9 pe/100 ns)
                fShare = 1.0                   # fraction of the pixel light in the brightest PMT (trigger only)
            ):

        self.files = files
        self.save_hdf5 = save_hdf5
        self.output_file = output_file
        self.verbose = verbose
        self.nRep = nRep
        self.nMax = nMax
        self.slant = slant
        self.IsHIRESI = IsHIRESI
        self.Xtel = Xtel
        self.Ytel = Ytel
        self.Ztel = Ztel
        self.MaxDist = MaxDist
        self.RMinGen = RMinGen
        self.RMaxGen = RMaxGen
        self.ZenMinGen = ZenMinGen
        self.ZenMaxGen = ZenMaxGen
        self.ZenFixed = ZenFixed
        self.ElevMin = ElevMin
        self.ElevMax = ElevMax
        self.AziMin = AziMin
        self.AziMax = AziMax
        self.HAL = HAL
        self.HALZ = HALZ if HALZ is not None else Ztel
        self.AScaH = AScaH
        self.mirrorArea = mirrorArea
        self.telEff = telEff
        self.intTime = intTime
        self.numPMTact = numPMTact
        self.numPMTadj = numPMTadj
        self.numPMTtrig = numPMTtrig
        self.pixThr = pixThr
        self.trigWindows = None if trigWindows is None else np.asarray(trigWindows, dtype=float)
        self.trigFrame = trigFrame
        self.x0 = x0
        self.lambdaGH = lambdaGH
        self.pixsize = pixsize
        self.seed = seed

        # Electronics constants
        self.nsbFlux = nsbFlux
        self.VG = VG
        self.gainADC = gainADC
        self.sigADC = sigADC

        self.missEnergyFunc = missEnergyFunc

        # Night-sky background directly in photoelectrons (overrides nsbFlux)
        self.nsbRatePe = nsbRatePe

        # Light sharing among the PMTs of a real 2D camera (trigger only)
        self.fShare = fShare

        # Aerosol attenuation length at sea level
        if HAL is not None and HALAtSea is not None:
            raise ValueError(
                "Provide either HAL (with HALZ and AScaH) or HALAtSea, not both."
            )
        
        elif HAL is not None:
            self.HALAtSea = HAL*np.exp(-self.HALZ/AScaH)
        
        else:
            self.HALAtSea = HALAtSea if HALAtSea is not None else 14000

        self.rTel = np.array([Xtel, Ytel, Ztel])
