# Codebase

## Pipeline

- `crossmatch.py` — TNS and SCAT loaders, declination-window visit cut, visit-level skycell selection, one-catalog-at-a-time match, neighborhood cache, `object_summary` (one row per TNS name), Kron AB light curves (`save_light_curves`), aperture limit, and cutouts that open one coadd per skycell. Roman imports are inside the MAST and cutout functions. `python crossmatch.py` prints the TNS prefilter counts and does not query MAST.
- `crossmatch.ipynb` — manual driver. Config cell, then candidate, catalog, object-summary, light-curve, and cutout cells. `DO_CATALOGS` and `DO_CUTOUTS` default to false. Products go to `products/tns/`. Light curves and cutouts use catalog matches within `CUTOUT_MATCH_ARCSEC` (0.25).
- `review_pages.py` — local only. One PDF page per matched object: the cutout PNG, the light-curve PNG when it exists, and TNS-dump fields. Writes `products/tns/matched_pages.pdf`. Does not query MAST.
- `roman_panstarrs.py` — local only. One PNG per FITS cutout that has a celestial WCS: a Pan-STARRS gri color JPEG beside the Roman stamp. Writes `products/tns/panstarrs/{name}_roman_panstarrs.png`. Does not query MAST. Needs `panstamps`.
- `panstarrs_photometry.py` — local only. For those comparison names, inverse-variance-combine Kron AB points in the same filter that span less than a day, add 0.1 mag in quadrature, and subtract a flat ΛCDM distance modulus (H0=70, Om0=0.3). Writes `products/tns/panstarrs/photometry.csv` and a per-visit `photometry_visits.csv`. Does not query MAST.
- `products/` — created at runtime and gitignored. The TNS run writes `products/tns/candidates.csv`, `transient_matches.csv`, `neighborhoods/*.csv`, `lightcurves/*.png`, `cutouts/*.png`, `cutouts/*.fits`, `panstarrs/*.png`, `panstarrs/photometry.csv`, `panstarrs/photometry_visits.csv`, and `matched_pages.pdf`. An earlier SCAT run may still have files in `products/` itself.

## Catalogs and visit lists

- `tns/tns_list_trim.csv` — full public TNS object list with the columns the match uses (215,618 rows). This is the notebook input.
- `tns/tns_public_objects.csv` — same objects, extra columns. Gitignored (over 100 MB). Read by `review_pages.py`, not by the match.
- `scat_dr1/scat_dr1_v2.0.0_sources.csv` — SCAT DR1 v2.0.0 source table, one row per transient, with host columns. First line is a comment. `load_scat` still reads it. The notebook does not.
- `visit_lists/visits_A.csv` … `visits_R.csv` — commissioning visit lists (visit id, CAR, start time, filters, exposure type, WFI center, position angle).
- `visit_lists/visits_A (1).csv` — duplicate of `visits_A.csv`. Gitignored and skipped by `load_visits`.

## Docs

- `README.md` — what the repo does, Nexus quick start, example commands.
- `docs/overview.md` — purpose, default test, stages, and how to widen the run.
- `docs/agent_notes.md` — visit-id padding, query caps, memory, the deferred host match, and what not to run locally.
- `docs/codebase.md` — this file.

## Tutorials

Copies of the Roman Research Nexus notebooks. They are the reference for the MAST and cutout calls. Nothing in `crossmatch.py` imports them.

- `tutorials/data_discovery_and_access.ipynb` — `MastMissions`, product suffixes, streaming a `_cat.parquet`.
- `tutorials/roman_cutouts.ipynb` — `ASDFCutout`, lite cutouts, and the instruction to batch coordinates on one file.
- `tutorials/aperture_photometry.ipynb` — `aper04` is a 0.4 arcsec aperture; RomanCal background subtraction on a full image.
- `tutorials/catalog_database_access.ipynb` — TAP/astroquery catalog pattern. Commissioning prompt catalogs are per-skycell parquet files, not this merged service.
- `tutorials/working_with_asdf.ipynb` — ASDF layout.
- `tutorials/time_domain_analysis.ipynb` — simulated transient photometry.
- `tutorials/measuring_galaxy_shapes.ipynb` — galaxy shape measurements.
- `tutorials/grism_spectral_extraction.ipynb` — grism extraction. Not used; the crossmatch keeps `WFI_IMAGE` visits.
- `tutorials/LLM_Agent_Tutorial.ipynb` — unrelated API tutorial shipped with the notebook set.
