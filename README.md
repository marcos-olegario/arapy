[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23705630.svg)](https://doi.org/10.5281/zenodo.23705630)

# ARAPy

**ARAPy** simulates the response of fluorescence telescopes
to longitudinal profiles of extensive air
showers simulated with CONEX.

The package emulates the detection chain: shower geometry sampling,
fluorescence light emission (Kakimoto et al. yield, Bunner spectrum),
atmospheric propagation (Rayleigh + Mie), telescope efficiency, night-sky
background and electronics noise integrated over the light pulse of each
pixel, pixel trigger (whole pulse or TA-style sliding windows) and
topological trigger, and Gaisser-Hillas reconstruction of the longitudinal
profile with calorimetric energy estimation. Cherenkov light is not
included, and the profile is reconstructed with the true shower geometry.

## Installation

Requires Python ≥ 3.12.

```bash
git clone https://github.com/marcos-olegario/arapy.git
cd arapy
pip install -e .                # the package only
pip install -e ".[examples]"    # + matplotlib, pandas, jupyter for the example notebooks
```

Dependencies (installed automatically): `numpy`, `scipy`, `h5py`,
`uproot`, `tqdm`.

## Quick start

Run from the root of the repository, using one of the example CONEX files:

```python
from arapy import DataCard, Simulation

datacard = DataCard(
    files=["examples/data/proton_sibyll23d_lgE18.1.root"],   # CONEX .root files
    nRep=10,                  # geometries drawn per shower
    seed=42,                  # reproducible run (None: random)
    save_hdf5=True,           # optional: also write the events to disk
    output_file="events.h5",
)

sim = Simulation()
sim.Run(datacard)             # default cuts: trigger + converged GH fit

out = sim.out                 # arrays of the surviving events
print(out.nSim, out.nTrigger, out.nSurvs)  # simulated, triggered, and selected events
print(out.XmaxRec, out.E0Rec_GH)           # reconstructed Xmax, log10(E0/eV)
```

After the run, `sim.out` always holds numpy arrays with one entry per
surviving event (e.g. `E0Sim`, `E0Rec_GH`, `XmaxSim`, `XmaxRec`,
`NmaxRec`, `ZenAng`, `RpCut`, `Npmt`, `ChisqNDOFGH`) and the observed
profiles `depth_obs` / `prof_obs` with their uncertainties `err_obs`.
With `save_hdf5=False` nothing is written to disk.

### Quality cuts

`Run` accepts an optional function `ApplyCuts(shower, telescope, pmt)`
that sets `shower.cut` (bool) and `shower.cutReason` (int in `[0, 40)`,
counted in `sim.out.cutReason`). It must reject events without trigger
or without a Gaisser-Hillas fit:

```python
def ApplyCuts(shower, telescope, pmt):
    if not shower.Trigger:
        shower.cut, shower.cutReason = True, 0
    elif not shower.FitGH or not shower.XmaxVis:
        shower.cut, shower.cutReason = True, 1
    else:
        shower.cut = False

sim.Run(datacard, ApplyCuts)
```

## Examples

The [`examples/`](examples) folder contains two Jupyter notebooks:

| Notebook | What it shows | Input data | Run time |
| -------- | ------------- | ---------- | -------- |
| [`get_started.ipynb`](examples/get_started.ipynb) | Tutorial: CONEX input, `DataCard`, running a simulation, custom cuts, results in memory and in HDF5, trigger efficiency and aperture, comparing detector configurations | included (`examples/data/proton_*.root`, 3 files × 10 showers) | ~1 min |
| [`TA2013_aperture.ipynb`](examples/TA2013_aperture.ipynb) | Comparison with the Telescope Array monocular analysis (Abu-Zayyad et al. 2013): exposure, $R_p$ and $\Psi$ distributions, $N_{pe}$/degree and $N_{\max}$ resolution. Reproduces the figures of the ARAPy paper | TA data included (`examples/data/TA2013/`); simulation caches or CONEX library external (see the notebook) | seconds with the caches; ~10 min per configuration to simulate (20 processes) |

Run them from inside `examples/`, so that the relative paths to `data/` work.

## Input format

ARAPy reads CONEX ROOT files with `uproot`, from the `Shower` tree
(branches `lgE`, `zenith`, `azimuth`, `Xfirst`, `X0`, `Xmax`, `Nmax`,
`p1`–`p3`, `chi2`, `dEdXmx`, `nX`, `X`, `N`, `dEdX`).
The energy-deposit profile is placed in many geometries along the slant
depth, so the CONEX showers must be simulated at a zenith angle at least as
large as the largest one sampled (`ZenMaxGen`); deeper parts of the track are
otherwise set to zero. Any primary and hadronic interaction model can be used.

## Main parameters

All parameters are set in `DataCard` (`help(DataCard)` lists all of them
with units). Lengths in m, angles in degrees, times in µs.

| Group | Parameter | Default | Description |
| ----- | --------- | ------- | ----------- |
| Run | `nRep`, `nMax` | 1, `None` | geometries per shower, maximum number of showers |
| | `seed` | `None` | random seed (`None`: not reproducible) |
| Generation | `RMinGen, RMaxGen` | 0, 35e3 | core generation ring |
| | `ZenMinGen, ZenMaxGen` | 0, 60 | generated zenith range (∝ sin 2θ) |
| | `ZenFixed` | `None` | fixed zenith angle (random azimuth) |
| Telescope | `Xtel, Ytel, Ztel` | 0, 0, 1597 | telescope position |
| | `ElevMin, ElevMax` | 3, 31 | field of view in elevation |
| | `AziMin, AziMax` | 0, 360 | field of view in azimuth |
| | `MaxDist` | 40e3 | maximum observation distance |
| | `mirrorArea`, `telEff` | 5.1 m², 0.2 | mirror area, total optical efficiency |
| | `pixsize` | 1 | pixel angular size |
| Atmosphere | `HALAtSea`, `AScaH` | 14000, 1200 | aerosol attenuation length at sea level, scale height |
| | `HAL`, `HALZ` | `None`, `Ztel` | alternative: attenuation length at height `HALZ` (do not give both `HAL` and `HALAtSea`) |
| Electronics | `intTime` | 0.1 | FADC time bin |
| | `nsbFlux` / `nsbRatePe` | 200 / `None` | night-sky background [photons/(m² deg² µs)] / directly in pe/µs per pixel |
| | `VG`, `gainADC`, `sigADC` | 0.4, 0.8, √3.3 | PMT gain variance, pe per ADC count, ADC noise per bin |
| Trigger | `pixThr` | 4 | pixel threshold [σ of the background] |
| | `trigWindows` | `None` | sliding-sum widths, e.g. TA `(1.6, 3.2, 6.4, 12.8)`; `None`: whole pulse |
| | `trigFrame` | `None` | adjacent pixels must arrive within this time (TA: 25.6) |
| | `numPMTact`, `numPMTadj` | 5, 3 | active / adjacent pixels |
| Profile fit | `x0`, `lambdaGH` | -100, 70 | GH fit: fixed X0 (`None` = free) and λ [g/cm²] |
| | `numPMTtrig` | 3 | minimum number of points for the fit |
| | `missEnergyFunc` | Abbasi et al. 2023 | invisible-energy correction, E_cal [EeV] → E0 [EeV] |

## HDF5 output

Each surviving event is stored as a group `run_NNNNNNN` containing
scalar attributes (geometry, signal and reconstruction quantities, e.g.
`Rp`, `zenAng`, `chi0`, `nPMTtr`, `ChisqNdofGH`, `EnSim`, `E0EeV`,
`EcalEeV`, `trigSpan`, `WtrigMed`) and the datasets:

- `depth_med`, `long_med`, `long_err`: observed (reconstructed) profile and its uncertainties;
- `depth_sim`, `long_sim`: CONEX energy-deposit profile;
- `params_rec`, `params_sim`: GH parameters (dE/dX max, Xmax, X0);
- `core`: core position.

## What's new in 2.x

Version 2 changes the detector response, so its results (photoelectron
counts, trigger efficiency, aperture) are **not directly comparable** with
v1.0.0:

- the signal of each pixel is the total number of photoelectrons of its light
  pulse, and the background and electronics noise are integrated over the
  same pulse (v1 used a single integration window);
- the pulse duration includes the light travel-time difference along the track;
- configurable pixel trigger: threshold `pixThr`, TA-style sliding windows
  `trigWindows`, timing requirement `trigFrame`;
- new `DataCard` options: `seed`, `ZenMinGen`, `ZenFixed`, electronics
  constants, `nsbRatePe`, `HAL`/`HALAtSea` handling and a user-defined
  `missEnergyFunc`;
- wider X0 bounds in the free-X0 Gaisser-Hillas fit;
- example notebooks in `examples/`.

## Lineage

ARAPy is a Python modernization of the C++/ROOT program of V. de Souza
et al. ([Phys. Rev. D **72** (2005) 103009](https://doi.org/10.1103/PhysRevD.72.103009)),
extended by W. Carvalho Jr. et al.
([Astropart. Phys. **28** (2007) 89](https://doi.org/10.1016/j.astropartphys.2007.04.010)).
The fluorescence spectrum in `arapy/fluspc.dat` is the one measured by
A. N. Bunner (PhD thesis, Cornell University, 1967), as used in the
original program.

## Citation

If you use ARAPy, please cite the accompanying paper and the Zenodo record
of the version you used. The DOI [10.5281/zenodo.23705630](https://doi.org/10.5281/zenodo.23705630)
always resolves to the latest version. The DOI of each version is listed there.

> M. Olegario and V. de Souza, *ARAPy: an open-source tool for simulating
> the fluorescence detector response to air-shower longitudinal
> profiles* (in preparation).

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## Acknowledgments

This work was supported by the São Paulo Research Foundation (FAPESP),
grants No. 2021/01089-1 and 2024/08946-5. We thank the National Laboratory for 
Scientific Computing (LNCC/MCTI, Brazil) for providing HPC resources on the 
SDumont supercomputer (http://sdumont.lncc.br).

## Use of AI Tools

AI tools were used to improve code presentation, including formatting and organizing code examples for clarity and readability. All code was planned, reviewed, and edited by the authors, who take full responsibility for the content of this repository.

## License

MIT — see [LICENSE](LICENSE).
