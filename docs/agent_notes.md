# Agent notes

## Where this runs

MAST Roman queries, `astrocut`, and `roman_datamodels` are on the Roman Research Nexus kernel, not on a normal local checkout. Do not debug those imports locally, and do not add a local pip install of the Roman stack. Local checks are `python crossmatch.py` and the candidate, polygon, and aperture helpers in `crossmatch.py`. Those need numpy, pandas, and (for the aperture helper only) photutils.

`astroquery` on a laptop can be an older release than the Nexus beta client. The MAST calls follow the Nexus tutorials in `tutorials/data_discovery_and_access.ipynb` and `tutorials/roman_cutouts.ipynb`. If `select_cols` is rejected, `query_criteria` is retried once without it.

## visit_id

Visit lists are zero-padded 19-digit strings (`0108701001001001001`). Reading the column as an integer drops the leading zero. `visit_id_str` restores an 18-digit all-numeric value by prefixing one zero. The prompt skycell wildcard is `r{first 5}_p_v{last 14}_*`, for example `r01087_p_v01001001001001_*`. The old notebook search `r0` + `visit_id` was aimed at L2 file names and never tested whether a transient was inside a footprint.

## Query limits and memory

The TNS catalog pass does not cone-search once per source. `query_visit_datasets` asks for one visit's `fileSetName` wildcard, capped at `VISIT_QUERY_LIMIT` (500). A result that long is used, and every row for that visit notes that the visit may be truncated. If the service rejects `limit`, the query is retried once without it and the note says truncation was not checked.

MAST cone searches still reject radii above 30 arcmin. `query_skycell_datasets` keeps that cone for a single coordinate. The notebook does not call it.

`s_region` is parsed once per visit. A source outside every polygon gets an empty `fileset` and no download. If no polygon parses, the visit's products are skipped. Do not fall back to every dataset row in the visit.

`get_product` materializes a full catalog. A tutorial detector catalog was about 1e5 rows. Subset to ra, dec, label, `is_extended*`, `kron*`, `psf*`, and `aper04*` immediately, and never concatenate catalogs. One skycell is in memory at a time, then deleted. While it is open, rows within the cutout radius of each target are written to `products/tns/neighborhoods/`. The cutout cell does not read that file and does not call `get_product` on the catalog.

`transient_matches.csv` is appended after each visit. A re-run skips those visit ids unless `RECOMPUTE` is true. Do not launch a second notebook against the same products directory. A missing newline glues the next TNS name onto the previous `note` (one such line is in the downloaded table, before `2022rhp`). `_load_match_table` splits that row and prints the name. It does not rewrite the file. `_append_match_rows` writes a newline first when the existing file does not end with one.

Do not call `get_product_list` on every L2 exposure of a visit. Dataset L has visits with tens of exposures times 18 detectors.

L3/L4 products may be absent for early commissioning visits. The row note records that and the loop continues.

## Footprints and hosts

`search_around_sky` failed on astropy 5.1 (`concatenate() got an unexpected keyword argument 'dtype'`). Separations are a numpy haversine on a declination window, not a full cross product.

The notebook prefilter is 0.45 deg because a WFI corner sits about 0.43 deg from the visit center. 0.25 deg misses those corners. `s_region` is still the footprint test.

SCAT DR1 has no `2026ahvu` and no source within 0.5 deg of a Dataset H visit. The SCAT rows inside 0.45 deg are mostly Dataset E, plus a few in D and C. The TNS prefilter is not: it touches nearly every imaging visit.

The TNS notebook does not match hosts. `load_scat` still copies `host_ra` and `host_dec` when those columns exist, and `_has_host` returns false when they are missing instead of raising. A later host pass can use the same 1 arcsec radius. A miss means no catalog row at that coordinate, not that the galaxy is absent from the image. Large galaxies can be shredded, so the nucleus can sit more than 1 arcsec from `host_ra/dec`. Raise `MATCH_RADIUS_ARCSEC` rather than inventing a new host from `is_extended`.

`tentative_host` is copied for SCAT rows. Stellar rows with null host coordinates do not get a host row.

## Full imaging list

`python crossmatch.py` is the TNS prefilter at 0.45 deg: 25,174 rows, 1,870 sources, 3,918 of 3,976 imaging visits. The 0.25 deg SCAT cut is still 13 rows and 7 sources (`2018giv` and `2019hco` each have a second Dataset E visit near 0.23 deg; `2019wrm` is five Dataset C filters at one pointing). 0.45 deg is the corner-safe prefilter, not a license to download every visit. `s_region` decides which skycells are opened.

The notebook object cell is one row per TNS name (`object_summary`). On the current match table that is 1,870 objects, 1,026 with a catalog match, and 517 whose closest match is within 0.25 arcsec. Those 517 are the cutout list. The 6,034 visits inside 0.25 arcsec stay in the visit table; `2022rhp` and `2021nwk` are about 2,500 of them and become two stamps.

`CUTOUT_MATCH_ARCSEC = 0.25` keeps the closest matched visit per object. `CUTOUT_MAX` then keeps that many closest objects. `None` cuts every in-footprint row, grouped by fileset, including non-detections, and `CUTOUT_MAX` then keeps the first rows in candidate order. The PNG is `{tns_name}_{filter}_{visit_id}_transient.png`. There is no host role. `select_cutout_targets` still prefers a SCAT host when called directly; the notebook uses the fileset filter instead, so an outside-footprint row does not consume the cap. The cutout loop rewrites the full visit table after each skycell.

## Photometry and cutouts

Catalog columns are either unbanded (`aper04_flux`) or banded (`aper04_f146_flux`). PSF-matched names containing `fNNNm` and `forced_` columns are skipped when a plain column exists. `phot_columns` records which names were used.

`save_light_curves` runs before any coadd is opened. A point is a catalog match inside `CUTOUT_MATCH_ARCSEC` with a fileset and a finite `kron_abmag`. These are prompt-catalog Kron magnitudes at the TNS coordinate, not difference-image fluxes, so a faint transient on a bright host can look flat. Time is `candidates.start_utc` joined on `tns_name` and `visit_id` (the match table has no time column). A row with no parseable start is dropped, and an object needs two remaining points. Filter colors are fixed (`F146` is orange on every object). PNGs are overwritten at `products/tns/lightcurves/{tns_name}.png`. `CUTOUT_MATCH_ARCSEC = None` plots every catalog match with a finite Kron mag.

``ASDFCutout.cutouts`` is a ``Table`` property. Building that table, iterating its rows, or calling ``np.array(..., dtype=float)`` on a ``Table``/``Row`` raises ``ValueError: Datatype coercion is not allowed``. Read ``cutouts_by_file`` and cast only a real ndarray (``_bare_ndarray`` then ``_float_image``). The same error from inside ``ASDFCutout`` falls back to ``Cutout2D`` on ``roman.data.__array__()``, which copies the stamp only. The cutout path prints flushed ``cutout:`` lines, including the traceback. The last line is the step that was running when it stopped. Presigned URL query strings are not printed.

Lite cutouts do not include a photometric conversion. Limits are 5 * robust rms * sqrt(aperture area) in image units, with a 0.4 arcsec aperture and a 3.5–6.5 arcsec sky annulus. The old 2.4–2.8 arcsec ring was about four pixels wide and sat on the source. The missing zeropoint leaves AB mag blank; it does not skip the sky subtraction. The pixel scale used to place that aperture is the nominal 0.11 arcsec/pixel. The aperture and the sky annulus are not drawn. Nearby catalog sources are not marked on the stamp. This pass does not draw a host. The source is marked with two ticks, just below it and just to its right, in image pixels, so the marks do not cover the source. The FITS file is the stamp resampled north-up and east-left onto a TAN grid at the local pixel scale, so it lines up with a panstamps cutout. The PNG stays in the native coadd orientation, and the aperture sum is measured there before the resample. A failed FITS write is logged and does not drop the PNG. The stretch is zscale. A PNG already on disk is not redrawn, so a style change stays invisible until that file is deleted. The cutout notebook cell reloads `crossmatch` before calling it; a kernel that still holds the earlier import writes the old unmarked PNG. A position off the stamp is logged and not drawn. 2021yjg's SCAT host is 12.6 arcsec away, so a 15 arcsec stamp (half-width 7.5 arcsec) does not contain both; a later host pass has to raise `CUTOUT_ARCSEC` above twice that separation, and recompute the neighborhood, to see both. AB mag is left blank. Do not load the full coadd with `roman_datamodels` and do not run a full-image `Background2D` for this test. The preview does not reload the skycell catalog and does not mark nearby sources. One coadd stays open for every TNS coordinate in that skycell; each stamp is copied, drawn, and dropped before the next coordinate. `ASDFCutout` is not used for this loop because it materializes every coordinate in the call. A stamp whose PNG is already on disk is skipped, and `transient_matches.csv` is rewritten after each skycell. An all-blank `cutout_png` or `limit_unit` column is read as float64. pandas then rejects the path string (`Invalid value '...' for dtype 'float64'`). `_ensure_text_column` turns those columns into text on load and again before the path is stored, including a frame already held in the kernel.

`DO_CUTOUTS` defaults false. `CUTOUT_MATCH_ARCSEC` defaults to 0.25. `CUTOUT_ARCSEC` is 15, which covers the 6.5 arcsec sky annulus. The neighborhood radius stored at match time is `CUTOUT_ARCSEC / 2 + 1`. The stamp does not draw those rows. Growing the stamp after the catalog cell leaves the extra neighborhood rows out until that visit is recomputed.

## Pan-STARRS comparison

`python roman_panstarrs.py` reads FITS already in `products/tns/cutouts/`. It does not rebuild a stamp and does not query MAST. A file is kept only when `CTYPE` is celestial and `RA_OBJ`/`DEC_OBJ` are finite. The three stamps whose comment says there is no WCS (`2023ucy`, `2026ajkc`, `2026qdq`) are skipped.

The JPEG width is `NAXIS * PIXSCAL`, not a fixed 60 arcsec. The current north-up stamps are 545 pixels at about 0.055 arcsec/pixel, so the field is about 30 arcsec. A 60 arcsec Pan-STARRS image is twice that field: the same stars sit at half the fractional radius. They line up when the JPEG uses the stamp width. `--fov-arcsec` overrides it. Color JPEGs are cached at `products/tns/panstarrs/cache/{name}_gri_{arcsec}.jpeg`. panstamps upsamples the color JPEG to at least 1200 pixels, so a 30 arcsec JPEG looks blocky. That is the downloader, not a second resample in this script.

`python panstarrs_photometry.py` reads those comparison PNG names and does not rebuild the figures. Photometry is Kron AB inside 0.25 arcsec (`light_curve_rows` with `min_points=1`), not the aperture sum on the stamp. A bin is one filter, and it closes when the next visit is 1 day or more after the bin's first visit, so a chain of nightly points does not collapse into one row. Weights are `1/kron_abmag_err**2`. The 0.1 mag systematic is applied after the mean, and the same 0.1 mag is added on each visit row. `2026nhc` has two F106 visits ~50 minutes apart that differ by ~0.9 mag; the inverse-variance mean follows the smaller catalog error. Absolute magnitude is `app_mag - distmod` from `FlatLambdaCDM(H0=70, Om0=0.3)`. No K-correction and no Milky Way extinction. Redshift comes from `tns_list_trim.csv`, not from the redshift copied onto `transient_matches.csv` when that file was written. `2022lxg` is z=0.0214 there. `photometry_visits.csv` is every match-table visit for those names. `2026abuz` and `2026qdd` each have a second visit with no catalog source, so those magnitude cells are empty. Phase on the summary is the weighted visit time; phase on a visit row is that visit's start.

The figure title is `SN {type} {name} at z={redshift}` from `tns_list_trim.csv`. A type such as `Ia` is written `SN Ia`; `SN Ia` is left as stored. A missing redshift drops `at z=`. The Pan-STARRS corner is `Pan-STARRS Pre-discovery gri`. The Roman corner is `Roman {filter} at +{phase}d after discovery`. Both labels are the color name `yellow` with a black stroke. The ticks stay `#e69f00`. Phase in that corner is visit `start_utc` from `visit_lists/` minus `discoverydate` from `tns/tns_list_trim.csv`, in days to one decimal, with a sign. A missing time drops `at +Nd after discovery` from the Roman corner and the script prints the reason. The Roman stretch is `ImageNormalize` plus `LogStretch(a=15)` from the 16th to the 99.5th percentile of finite pixels. The default `a=1000` lifts the sky to gray. It is not `LogNorm`: sky-subtracted pixels go negative. NaN pixels, a few rows at the edge of the resample, are drawn mid-gray. `ImageNormalize(clip=True)` maps those NaNs to the top of the scale, so they draw white; the norm is built with `clip=False`. The target mark is a thick right-and-bottom tick pair with a gap of the 0.4 arcsec aperture plus two pixels. The same mark is at the JPEG center.

## Review pages

`python review_pages.py` embeds the PNGs already on disk. It does not redraw them, so a cutout style change stays invisible until that PNG is deleted and the cutout cell is rerun. The stamp is the closest catalog match. The light curve is every match inside the same separation, and the Kron axis is autoscaled. Reporter and internal-name text is clipped on the page; the dump CSV still has the full string.

## Repository

`tns/tns_list_trim.csv` is the crossmatch input. `tns/tns_public_objects.csv` is the same 215,618 objects with more columns, about 118 MB, and must stay gitignored. `visit_lists/visits_A (1).csv` is an identical copy of `visits_A.csv`.

`products/` is gitignored. The TNS notebook writes under `products/tns/` so an older SCAT run in `products/` is not overwritten. `visit_id` has to be written and read as text or the leading zero disappears again.

At planning time `gh` was logged in as `mt-astro` with an invalid keyring token (`gh auth refresh -h github.com`).
