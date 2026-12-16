# Agent notes

## Where this runs

MAST Roman queries, `astrocut`, and `roman_datamodels` are on the Roman Research Nexus kernel, not on a normal local checkout. Do not debug those imports locally, and do not add a local pip install of the Roman stack. Local checks are `python crossmatch.py` and the candidate, polygon, and aperture helpers in `crossmatch.py`. Those need numpy, pandas, and (for the aperture helper only) photutils.

`astroquery` on a laptop can be an older release than the Nexus beta client. The MAST calls follow the Nexus tutorials in `tutorials/data_discovery_and_access.ipynb` and `tutorials/roman_cutouts.ipynb`. If `select_cols` is rejected, `query_criteria` is retried once without it.

## visit_id

Visit lists are zero-padded 19-digit strings (`0108701001001001001`). Reading the column as an integer drops the leading zero. `visit_id_str` restores an 18-digit all-numeric value by prefixing one zero. The prompt skycell wildcard is `r{first 5}_p_v{last 14}_*`, for example `r01087_p_v01001001001001_*`. The old notebook search `r0` + `visit_id` was aimed at L2 file names and never tested whether a transient was inside a footprint.

## Query limits and memory

MAST cone searches reject radii above 30 arcmin. The skycell query uses that maximum, then keeps rows whose `s_region` polygon contains the source. A missing polygon falls back to the cone-search row and says so in `note`.

`get_product` materializes a full catalog. A tutorial detector catalog was about 1e5 rows. Subset to ra, dec, label, `is_extended*`, `kron*`, `psf*`, and `aper04*` immediately, and never concatenate catalogs. The function keeps at most the last catalog, for a repeated fileset.

Do not call `get_product_list` on every L2 exposure of a visit. Dataset L has visits with tens of exposures times 18 detectors.

L3/L4 products may be absent for early commissioning visits. The row note records that and the loop continues.

## Footprints and hosts

`search_around_sky` failed on astropy 5.1 (`concatenate() got an unexpected keyword argument 'dtype'`). Separations are a chunked numpy haversine.

The 0.25 deg cut is not the WFI field. Corners of a visit can lie outside it. `s_region` is the footprint test.

SCAT DR1 has no `2026ahvu` and no source within 0.5 deg of a Dataset H visit. Sources within 0.45 deg of an imaging center are mostly Dataset E, plus a few in D and C.

The host is the SCAT coordinate, matched with the same 1 arcsec radius. A miss means no catalog row at that coordinate, not that the galaxy is absent from the image. Large galaxies can be shredded, so the nucleus can sit more than 1 arcsec from `host_ra/dec`. Raise `MATCH_RADIUS_ARCSEC` rather than inventing a new host from `is_extended`.

`tentative_host` is copied. Stellar rows with null host coordinates do not get a host row.

## Full imaging list

`candidate_sources(..., datasets=None, max_sources=None, nearest_only=False)` is 13 rows: 7 sources. `2018giv` and `2019hco` each have a second Dataset E visit near 0.23 deg. `2019wrm` is five Dataset C filters at one pointing and has no SCAT host. A visit past the WFI corner can survive the 0.25 deg prefilter and then fail `s_region`. Do not query every visit in a letter.

`CUTOUT_MAX = None` cuts every candidate row. The fileset lookup includes `visit_id`, and the PNG is `{tns_name}_{filter}_{visit_id}_{role}.png`. `max_objects=1` still means the first row with a SCAT host.

## Photometry and cutouts

Catalog columns are either unbanded (`aper04_flux`) or banded (`aper04_f146_flux`). PSF-matched names containing `fNNNm` and `forced_` columns are skipped when a plain column exists. `phot_columns` records which names were used.

``ASDFCutout.cutouts`` is a ``Table`` property. Building that table, iterating its rows, or calling ``np.array(..., dtype=float)`` on a ``Table``/``Row`` raises ``ValueError: Datatype coercion is not allowed``. Read ``cutouts_by_file`` and cast only a real ndarray (``_bare_ndarray`` then ``_float_image``). The same error from inside ``ASDFCutout`` falls back to ``Cutout2D`` on ``roman.data.__array__()``, which copies the stamp only. The cutout path prints flushed ``cutout:`` lines, including the traceback. The last line is the step that was running when it stopped. Presigned URL query strings are not printed.

Lite cutouts do not include a photometric conversion. Limits are 5 * robust rms * sqrt(aperture area) in image units, with a 0.4 arcsec aperture and a 2.4–2.8 arcsec sky annulus. The pixel scale used to place that aperture is the nominal 0.11 arcsec/pixel, and the PNG circles use that same scale so they match the summed pixels. Catalog markers and the other SCAT position use `Cutout2D.wcs`, then a constant shift that puts the stamp center on `position_cutout`. Without that shift a parent-image WCS places every marker off the chip. The rings are plotted as lines with a black halo, not `Circle` patches. The cutout notebook cell reloads `crossmatch` before calling it; a kernel that still holds the earlier import writes the old unmarked PNG. A position off the stamp is logged and not drawn. 2021yjg's SCAT host is 12.6 arcsec away, so a 15 arcsec stamp (half-width 7.5 arcsec) does not contain both; raise `CUTOUT_ARCSEC` above twice that separation to see both. AB mag is left blank. Do not load the full coadd with `roman_datamodels` and do not run a full-image `Background2D` for this test. The preview reloads that one skycell catalog and drops it after the PNG.

`DO_CUTOUTS` defaults false. The default target is the first candidate with a SCAT host, not `2018giv`.

## Repository

`tns/tns_public_objects.csv` is about 118 MB and must stay gitignored. `visit_lists/visits_A (1).csv` is an identical copy of `visits_A.csv`.

`products/` is gitignored. `visit_id` has to be written and read as text or the leading zero disappears again.

At planning time `gh` was logged in as `mt-astro` with an invalid keyring token (`gh auth refresh -h github.com`).
