# Codebase

## Pipeline

- `crossmatch.py` — loaders, closest-visit cut, skycell selection, catalog match, aperture limit, and optional cutout previews. Roman imports are inside the MAST and cutout functions. `python crossmatch.py` prints the default five candidates and does not query MAST.
- `crossmatch.ipynb` — manual driver. Config cell, then candidate, catalog, and cutout cells. `DO_CATALOGS` and `DO_CUTOUTS` default to false.
- `products/` — created at runtime. `candidates.csv`, `transient_matches.csv`, `host_matches.csv`, and `cutouts/*.png`. Gitignored.

## Catalogs and visit lists

- `scat_dr1/scat_dr1_v2.0.0_sources.csv` — SCAT DR1 v2.0.0 source table, one row per transient, with host columns. First line is a comment.
- `visit_lists/visits_A.csv` … `visits_R.csv` — commissioning visit lists (visit id, CAR, start time, filters, exposure type, WFI center, position angle).
- `visit_lists/visits_A (1).csv` — duplicate of `visits_A.csv`. Gitignored and skipped by `load_visits`.
- `tns/tns_list_trim.csv` — earlier trimmed TNS extract. Not read by the crossmatch.
- `tns/tns_public_objects.csv` — full public TNS dump. Gitignored (over 100 MB). Not read by the crossmatch.

## Docs

- `README.md` — what the repo does, Nexus quick start, example commands.
- `docs/overview.md` — purpose, default test, stages, and how to widen the run.
- `docs/agent_notes.md` — visit-id padding, query caps, memory, host match, and what not to run locally.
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
