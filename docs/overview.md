# Overview

The crossmatch asks which TNS coordinates land in the curated Roman commissioning imaging, and whether the prompt L4 skycell catalog contains a source there. Host association is a later pass. SCAT DR1 still loads, including the host columns already in that catalog, but the notebook does not use them.

The driver is `crossmatch.ipynb`. The functions live in `crossmatch.py`. Run the notebook from the repository root on the Roman Research Nexus. `DO_CATALOGS` and `DO_CUTOUTS` default to false and do not contact MAST until you set them.

The input is `tns/tns_list_trim.csv`: 215,618 objects, the same set as `tns/tns_public_objects.csv`. The public file stays gitignored because it is over GitHub's size limit.

## What the local prefilter is

`python crossmatch.py` keeps every imaging visit whose center is within 0.45 deg of a TNS coordinate, in every commissioning letter. That radius covers a WFI corner. It is not the footprint. The current counts are 1,870 sources, 25,174 source–visit rows, and 3,918 imaging visits. `s_region` drops a visit that does not contain the source, and that test happens before a catalog or a coadd is opened.

Some Dataset E visits were taken before final focus. Treat the first catalog fluxes from that field as a check that the files open, not as photometry for a paper.

## Stages

1. **Candidates.** Imaging visits only (`WFI_IMAGE`). Sources are sorted by declination and each visit searches only the dec band that can fall inside the radius, so the full TNS-by-visit block is never allocated. `nearest_only=True` keeps the single closest visit. `python crossmatch.py` prints counts by letter and does not query MAST.
2. **Catalogs.** One MAST query per selected visit, fileSetName wildcard `r{visit_id[:5]}_p_v{visit_id[5:]}_*`, with no per-source cone. Parse each `s_region` once. A source outside every polygon is a row with an empty fileset and no download. A visit with no parseable polygon is not fanned out across its dataset rows. Stream each occupied `_cat.parquet` once, keep ra/dec plus Kron, PSF, aper04, and `is_extended`, match every TNS coordinate in that skycell within 1 arcsec, write a small neighborhood table, then drop the catalog. Rows are appended to `transient_matches.csv` after each visit. A re-run skips visit ids already in that file unless `RECOMPUTE` is set.
3. **Objects.** One row per TNS name from the visit table. No MAST query. `best_sep_arcsec` is the closest catalog match. `cutout` marks an object whose closest matched visit is within 0.25 arcsec.
4. **Light curves.** No MAST query. One PNG per TNS name that has at least two catalog matches inside the cutout separation with a finite Kron AB mag. Time is `start_utc` from the candidate table. Filters share the axes, one color each, with brighter magnitudes toward the top. Files are `products/tns/lightcurves/{tns_name}.png` and are overwritten on a re-run. `CUTOUT_MATCH_ARCSEC = None` keeps every catalog match.
5. **Cutouts.** Optional, and off by default. One stamp per object: that closest match. `CUTOUT_MATCH_ARCSEC = None` cuts every in-footprint row, including non-detections, so a miss still gets a 5-sigma aperture limit in image units. One coadd is opened per skycell and one stamp is copied, measured, and closed before the next coordinate. PNG in the native coadd orientation, plus a FITS image resampled north-up and east-left with a TAN WCS. Nearby catalog sources are not marked, and the stamp does not download the catalog again. A PNG already on disk is skipped. The visit table written back is the full match table, not the per-object subset.

Host rows are not produced. `load_scat` and the host helpers remain for the later pass.

`python review_pages.py` does not query MAST. It writes `products/tns/matched_pages.pdf`, one landscape page per cutout whose object is inside 0.25 arcsec. The page is the existing stamp, the light curve when that PNG exists, and columns from `tns/tns_public_objects.csv`. `--require-lightcurve` drops stamps with fewer than two Kron points. `--limit` stops early.

`python roman_panstarrs.py` does not query MAST. It reads `products/tns/cutouts/*.fits` and keeps a file only when the header has a celestial WCS and finite `RA_OBJ`/`DEC_OBJ`. For each of those it downloads a Pan-STARRS gri color JPEG at the stamp's angular width (`NAXIS * PIXSCAL`) and writes `products/tns/panstarrs/{name}_roman_panstarrs.png`. Pan-STARRS is on the left. The figure title is `SN {type} {name} at z={redshift}`. The Pan-STARRS corner reads `Pan-STARRS Pre-discovery gri`. The Roman corner reads `Roman {filter} at +{phase}d after discovery`. The Roman panel is a mild log stretch from the 16th to the 99.5th percentile. Phase is the visit `start_utc` from `visit_lists/` minus `discoverydate` in `tns/tns_list_trim.csv`. `--fov-arcsec` forces a width. `--names` and `--limit` narrow the run.

`python panstarrs_photometry.py` does not query MAST. It keeps the TNS names that already have a comparison PNG. Kron AB magnitudes inside 0.25 arcsec, in one filter and spanning less than a day, are averaged with inverse-variance weights from `kron_abmag_err`. 0.1 mag is added in quadrature after that average. Absolute magnitude is the apparent magnitude minus `FlatLambdaCDM(H0=70, Om0=0.3).distmod(z)`. No K-correction. Phase is days from `discoverydate` to the weighted visit start. The summary CSV is `products/tns/panstarrs/photometry.csv` with columns `name`, `type`, `redshift`, `filter`, `phase`, `app_mag`, `app_mag_uncert`, `abs_mag`. `photometry_visits.csv` is one row per visit (`visit_id` plus the same magnitude columns). A visit with no Kron magnitude inside 0.25 arcsec leaves those magnitude columns blank. A missing redshift leaves `abs_mag` blank. Redshifts are read from `tns/tns_list_trim.csv`.

## Scaling

Do not query one catalog or one coadd per TNS row. The prefilter touches almost every imaging visit; the download count is the number of skycells that contain a source. Set `DATASETS=["E"]` and `CUTOUT_MAX` to a small integer for a smoke test. `products/tns/` holds the CSV, neighborhood, light-curve, cutout, and Pan-STARRS comparison output. `products/` from the earlier SCAT run is left alone.

## Input files

- `tns/tns_list_trim.csv` — working catalog. Columns used: name, ra, declination, type, redshift, discoverydate, discoverymag, filter (renamed to `discovery_filter`).
- `tns/tns_public_objects.csv` — same objects, more columns. Gitignored. `review_pages.py` reads the prefix, groups, internal names, reporters, and ADS bibcodes. The match itself still uses the trim file.
- `scat_dr1/scat_dr1_v2.0.0_sources.csv` — optional. `load_scat` still reads it. The notebook does not.
- `visit_lists/visits_A.csv` through `visits_R.csv` — commissioning visit lists. `visit_id` must stay a 19-digit string.
- `tutorials/` — Nexus tutorial notebooks used as the reference for MAST, parquet catalogs, aperture columns, and cutouts. They are not imported.
