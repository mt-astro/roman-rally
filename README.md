# roman-rally

Positional crossmatch of the full TNS object list to Nancy Grace Roman Space Telescope commissioning imaging. This pass matches the transient coordinate only. Host coordinates come later. It checks whether each position falls on a prompt skycell, whether the L4 catalog has a source there, and, when cutouts are turned on, writes a stamp with ticks just below and to the right of the source, plus a FITS image resampled north-up and east-left with a TAN WCS.

The crossmatch is meant to run on the Roman Research Nexus. A checkout on another machine can still build the candidate list. MAST, astrocut, and roman_datamodels are used only in the later notebook cells.

The working catalog is `tns/tns_list_trim.csv` (215,618 objects, the same set as the gitignored public dump). SCAT DR1 still loads through `load_scat` if you want the old five-source host check.

## Install and quick start

Clone the repository and start in the repository root. On the Nexus, open `crossmatch.ipynb` with the Roman Research Nexus kernel. Those packages are already installed there. Do not pip-install the Roman stack locally.

```bash
git clone git@github.com:mt-astro/roman-rally.git
cd roman-rally
python crossmatch.py
```

`python crossmatch.py` prints how many TNS objects sit within 0.45 deg of an imaging visit, and does not query MAST. In the notebook, leave `DO_CATALOGS` and `DO_CUTOUTS` false, run the candidate cell, and inspect the counts. Then set `DO_CATALOGS = True` and rerun the catalog cell. The object cell collapses that visit table to one row per TNS name and does not query MAST. Set `DO_CUTOUTS = True` only after that summary looks right. Each object then contributes one stamp: the closest catalog match within 0.25 arcsec.

## Examples

Candidate list for every commissioning letter, still local. The 0.45 deg radius is only a prefilter. `s_region` is the footprint test and runs on the Nexus before any catalog is opened:

```python
from crossmatch import load_tns, load_visits, candidate_sources, TNS_MAX_SEP_DEG

tns = load_tns("tns/tns_list_trim.csv")
visits = load_visits("visit_lists")
candidates = candidate_sources(
    tns, visits, datasets=None, max_sep_deg=TNS_MAX_SEP_DEG,
    max_sources=None, nearest_only=False,
)
```

The old SCAT DR1 five-source check, still local and still the function default:

```python
from crossmatch import load_scat, candidate_sources

scat = load_scat("scat_dr1/scat_dr1_v2.0.0_sources.csv")
candidates = candidate_sources(scat, visits, datasets=["E"], max_sep_deg=0.25, max_sources=5)
```

Catalog match on the Nexus, after the candidate table is acceptable. One metadata query per visit, then one skycell catalog at a time. Visits already written to `products/tns/transient_matches.csv` are skipped unless `recompute` is true:

```python
from astroquery.mast import MastMissions
from crossmatch import crossmatch_candidates

missions = MastMissions(mission="roman")
transient_matches, host_matches = crossmatch_candidates(
    missions,
    candidates,
    outdir="products/tns",
    neighborhood_radius_arcsec=15 / 2 + 1,
)
```

`host_matches` is empty on this pass. Widen the test by editing the notebook config, not by looping every source. `DATASETS = ["E"]` is the smoke test. `MATCH_RADIUS_ARCSEC` is the match radius at the TNS coordinate.

Light curves use the match table and the candidate start times. No MAST query. One PNG per object with at least two Kron AB magnitudes inside the cutout separation:

```python
from crossmatch import save_light_curves

points = save_light_curves(transient_matches, candidates, "products/tns", max_sep_arcsec=0.25)
```

One page per matched object, after the light curves and cutouts exist. No MAST query. The page puts the stamp next to the light curve and adds the prefix, groups, internal names, reporters, and ADS bibcodes from `tns/tns_public_objects.csv`:

```bash
python review_pages.py
```

Pan-STARRS comparison, after the FITS cutouts exist. No MAST query. Needs `panstamps` (`pip install panstamps`). One PNG per stamp that has a celestial WCS: Pan-STARRS gri on the left, Roman on the right. The JPEG is the same angular width as that stamp.

```bash
python roman_panstarrs.py
```

Combined magnitudes for those comparison objects. Same-filter visits that span less than a day are inverse-variance averaged, then 0.1 mag is added in quadrature. Absolute magnitude is the apparent magnitude minus the flat ΛCDM distance modulus (H0=70, Om0=0.3), with no K-correction. The summary is `products/tns/panstarrs/photometry.csv`. `photometry_visits.csv` beside it is one row per visit, with the visit id and that visit's magnitude when a Kron measurement exists.

```bash
python panstarrs_photometry.py
```

Outputs land in `products/tns/` (gitignored): `candidates.csv`, `transient_matches.csv`, `neighborhoods/*.csv`, `lightcurves/*.png`, `cutouts/*.png`, `cutouts/*.fits`, `panstarrs/*.png`, `panstarrs/photometry.csv`, `panstarrs/photometry_visits.csv`, and `matched_pages.pdf`.
