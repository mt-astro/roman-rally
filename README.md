# roman-rally

Positional crossmatch of SCAT DR1 transients, and the host galaxies already associated in that catalog, to Nancy Grace Roman Space Telescope commissioning imaging. The first test is five sources in the Kepler-field visits (Dataset E). It checks whether each position falls on a prompt skycell, whether the L4 catalog has a source there, and, when you turn cutouts on, writes a preview with the photometric aperture, sky annulus, and nearby catalog sources.

The crossmatch is meant to run on the Roman Research Nexus. A checkout on another machine can still build the candidate list. MAST, astrocut, and roman_datamodels are used only in the later notebook cells.

## Install and quick start

Clone the repository and start in the repository root. On the Nexus, open `crossmatch.ipynb` with the Roman Research Nexus kernel. Those packages are already installed there. Do not pip-install the Roman stack locally.

```bash
git clone git@github.com:mt-astro/roman-rally.git
cd roman-rally
python crossmatch.py
```

`python crossmatch.py` prints the five closest Dataset E candidates and does not query MAST. In the notebook, leave `DO_CATALOGS` and `DO_CUTOUTS` false, run the candidate cell, and inspect `products/candidates.csv`. Then set `DO_CATALOGS = True` and rerun the catalog cell. Set `DO_CUTOUTS = True` only after that table looks right.

## Examples

Candidate list for Dataset E, still local:

```python
from crossmatch import load_scat, load_visits, candidate_sources

scat = load_scat("scat_dr1/scat_dr1_v2.0.0_sources.csv")
visits = load_visits("visit_lists")
candidates = candidate_sources(
    scat, visits, datasets=["E"], max_sep_deg=0.25, max_sources=5,
)
```

Every imaging visit within 0.25 deg, all commissioning letters. This is 7 sources and 13 visit rows. The catalog cell then opens one skycell catalog per row:

```python
candidates = candidate_sources(
    scat, visits, datasets=None, max_sep_deg=0.25, max_sources=None, nearest_only=False,
)
```

Catalog match on the Nexus, after the candidate table is acceptable. This opens one skycell catalog at a time:

```python
from astroquery.mast import MastMissions
from crossmatch import crossmatch_candidates

missions = MastMissions(mission="roman")
transient_matches, host_matches = crossmatch_candidates(missions, candidates)
```

Widen the test by editing the notebook config, not by looping every visit. `DATASETS = None` searches every commissioning letter. Raise `MAX_SOURCES` only after a five-source run has produced a catalog table. `MATCH_RADIUS_ARCSEC` is the match radius at both the transient and the SCAT host coordinate.

Outputs land in `products/` (gitignored): `candidates.csv`, `transient_matches.csv`, `host_matches.csv`, and `products/cutouts/*.png`.
