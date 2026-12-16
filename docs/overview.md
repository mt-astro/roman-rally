# Overview

SCAT DR1 lists 1331 transients with host coordinates already assigned (`host_name`, `host_ra`, `host_dec`, `host_sep_arcsec`, `tentative_host`). This repo asks which of those positions land in the curated Roman commissioning imaging, and whether the prompt L4 skycell catalog contains a source at the transient and at the host.

The driver is `crossmatch.ipynb`. The functions live in `crossmatch.py`. Run the notebook from the repository root on the Roman Research Nexus. The default config is a five-source test and does not contact MAST until `DO_CATALOGS` is set true.

## What the default test is

Dataset E is the Kepler-field F146 snapshot program. The five nearest SCAT sources to an imaging visit center are `2018giv`, `2021yjg`, `2021udu`, `2021zhh`, and `2019hco` (separations about 0.04–0.15 deg). `2018giv` and `2019hco` have no host in SCAT. Dataset H (NGC 1433 / SN 2026ahvu) has no SCAT DR1 source, and `2026ahvu` is not in the table.

Some Dataset E visits were taken before final focus. Treat the first catalog fluxes as a check that the files open, not as photometry for a paper.

## Stages

1. **Candidates.** Imaging visits only (`WFI_IMAGE`). The notebook keeps every imaging visit within 0.25 deg of a SCAT source, in every commissioning letter. That is a prefilter, not the WFI footprint: `s_region` drops a visit that does not contain the source. `nearest_only=True` keeps the single closest visit. `python crossmatch.py` still prints the five closest Dataset E rows.
2. **Catalogs.** One MAST query per selected visit, fileSetName wildcard `r{visit_id[:5]}_p_v{visit_id[5:]}_*`. Keep a dataset whose `s_region` contains the transient. Stream that `_cat.parquet`, keep ra/dec plus Kron, PSF, aper04, and `is_extended` columns, match within 1 arcsec, then drop the table before the next file.
3. **Cutouts.** Optional. One coadd at a time for each candidate row, transient and SCAT host together. The PNG name includes the filter and visit id. It shows the 0.4 arcsec aperture, the sky annulus, Roman catalog sources on the stamp, and the other SCAT position when it is on that stamp. PNG only unless `SAVE_CUTOUT_ASDF` is set. A non-detection gets a 5-sigma aperture limit in image units. AB mag stays blank because lite cutouts have no zeropoint.

Host rows are skipped when SCAT has no host coordinate. `tentative_host` is copied through and is not a new association.

## Scaling

The full imaging prefilter is 7 SCAT sources and 13 visit rows (Datasets C and E only). Each row is one catalog query and, when cutouts are on, one coadd. The previous catalog is dropped before the next file opens. Do not loop every visit in a letter, and do not open full `_cal` images. Set `DATASETS=["E"]`, `MAX_SOURCES=5`, `NEAREST_ONLY=True`, and `CUTOUT_MAX=1` to reproduce the five-source test. `products/` holds the CSV and PNG output.

## Input files

- `scat_dr1/scat_dr1_v2.0.0_sources.csv` — working catalog. The first line is a `#` comment.
- `visit_lists/visits_A.csv` through `visits_R.csv` — commissioning visit lists from the Roman docs. `visit_id` must stay a 19-digit string.
- `tutorials/` — Nexus tutorial notebooks used as the reference for MAST, parquet catalogs, aperture columns, and `ASDFCutout`. They are not imported.
- `tns/` — earlier TNS extracts. The crossmatch does not read them. `tns_public_objects.csv` is gitignored because it is over GitHub's 100 MB file limit.
