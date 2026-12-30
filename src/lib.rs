//! Astrometric plate solver: finds where on the sky an astronomical image points
//! and returns a WCS (pixel to sky, and back) with optional SIP distortion.
//!
//! The solver runs in-process: no external program, no network. It reads FITS and
//! XISF files through [`rustafits`](https://docs.rs/rustafits) and matches the
//! stars against a star catalog on disk, made from Gaia DR3. Ready catalogs can
//! be downloaded, or built with this crate; the
//! [README](https://github.com/eg013ra1n/solvemyastro#readme) covers both.
//!
//! # Solving a frame
//!
//! ```no_run
//! use std::path::Path;
//!
//! use solvemyastro::layout::discover_layers;
//! use solvemyastro::{solve, Caches, SolveConfig, SolveHints, StarCache};
//!
//! fn main() -> anyhow::Result<()> {
//!     // The folder that holds `tier_500`, `tier_2000`, ...; opening maps the files.
//!     let tiers = discover_layers(Path::new("catalog"))
//!         .iter()
//!         .map(|dir| StarCache::open(dir))
//!         .collect::<anyhow::Result<Vec<_>>>()?;
//!     let layers: Vec<&StarCache> = tiers.iter().collect();
//!
//!     let hints = SolveHints {
//!         ra: Some(83.82),
//!         dec: Some(-5.39),
//!         pixel_scale_arcsec: Some(1.9),
//!         ..SolveHints::default()
//!     };
//!     let solution = solve(
//!         Path::new("frame.fits"),
//!         &hints,
//!         &Caches::layered(&layers),
//!         &SolveConfig::default(),
//!         None,
//!     )?;
//!
//!     let (ra, dec) = solution.wcs.pixel_to_sky(0.0, 0.0);
//!     println!("first pixel: {ra:.5} {dec:+.5}, {:.3} arcsec/px", solution.pixel_scale_arcsec);
//!     Ok(())
//! }
//! ```
//!
//! # Where to look
//!
//! - [`solve`] and [`solve_with_index`] solve a file. [`SolveHints`] says what is
//!   known about the frame, [`SolveConfig`] tunes the solver, [`SolveSolution`]
//!   is the answer.
//! - A search that ran and found nothing returns an error that downcasts to
//!   [`SolveFailure`], with the reason as a [`FailureClass`].
//! - [`accept`] is a set of last checks on a solution, the ones the command
//!   line runs.
//! - [`StarCache`] is one star catalog, [`Caches`] the set a solve reads,
//!   [`QuadIndex`] the optional index that makes blind solves fast.
//! - [`register`](fn@register) aligns one frame to another from their star positions,
//!   without a catalog.
//!
//! The other modules are the parts these are made of, public for tools that need
//! one step on its own.
//!
//! # Features
//!
//! Neither is on by default.
//!
//! - `catalog`: builds star catalogs from Gaia files (the modules
//!   `gaia`, `tiers` and `package`).
//! - `cli`: the `solvemyastro` command; includes `catalog`.
//!
//! # Logging
//!
//! Events go through [`tracing`]; the library installs no subscriber.

#![forbid(unsafe_op_in_unsafe_fn)]

use std::path::Path;

use anyhow::Result;

pub mod accept;
pub mod bins;
pub mod cache;
pub mod diag;
#[cfg(feature = "catalog")]
pub mod gaia;
pub mod healpix;
pub mod index;
pub mod layout;
pub mod manifest;
pub(crate) mod math;
pub(crate) mod nn;
pub mod orchestrate;
#[cfg(feature = "catalog")]
pub mod package;
pub mod project;
pub mod quad;
pub mod register;
pub(crate) mod refine;
pub mod select;
pub mod sip;
#[cfg(feature = "catalog")]
pub mod tiers;
pub mod verify;
pub mod wcs;
pub mod wcs_fit;

pub use cache::{LayeredCones, PixelCache, StarCache, StarRecord};
pub use diag::{BestAttempt, FailureClass, SolveFailure};
pub use index::QuadIndex;
pub use orchestrate::solve_bounded;
pub use register::{register, register_with_config, Registration};
pub use wcs::{SipCoefficients, WcsSolution};

/// Star caches passed to [`solve`]. Two modes:
///
/// * [`Caches::Layered`]: an ordered stack of density tiers, each adding fainter
///   stars to the ones before (`tier_500`, `tier_2000`, ...). This is what the
///   published catalogs are. Quad matching reads the first layer, and all of
///   them where it is too sparse; verification reads all of them. Construct
///   with [`Caches::layered`].
/// * [`Caches::Legacy`]: one `deep` catalog, plus an optional `bright`
///   sub-catalog used only for quad matching. Where a bright cone holds fewer
///   than [`SolveConfig::bright_fallback_threshold`] stars, the deep catalog is
///   read instead. Construct with [`Caches::deep_only`] or [`Caches::tiered`].
///
/// Both hold references only, so a value is cheap to copy.
#[derive(Clone, Copy)]
pub enum Caches<'a> {
    /// One deep catalog and an optional bright one.
    Legacy {
        /// Deep catalog. Used for verification, and for quad matching when there
        /// is no `bright` or its cone is too sparse.
        deep: &'a StarCache,
        /// Optional bright sub-catalog (`solvemyastro build-bright-cache` makes
        /// one). Quad matching tries it first and falls back to `deep` when its
        /// cone holds too few stars.
        bright: Option<&'a StarCache>,
    },
    /// Additive density-tier stack (base → deepest, disjoint magnitude bands).
    Layered {
        /// `layers[0]` is the fast base; the union of all layers is the full depth.
        layers: &'a [&'a StarCache],
    },
}

impl<'a> Caches<'a> {
    /// Single-catalog mode: quad matching and verification both read `deep`.
    pub fn deep_only(deep: &'a StarCache) -> Self {
        Self::Legacy { deep, bright: None }
    }

    /// A deep and a bright catalog: quad matching tries `bright` first and falls
    /// back to `deep` where it is too sparse. Verification always reads `deep`.
    /// For the density tiers use [`Caches::layered`].
    pub fn tiered(deep: &'a StarCache, bright: &'a StarCache) -> Self {
        Self::Legacy { deep, bright: Some(bright) }
    }

    /// Density-tier mode: `layers[0]` is the base, and all layers together are
    /// the full depth. One layer solves exactly as [`Caches::deep_only`]. An
    /// empty slice makes the solve return an error.
    pub fn layered(layers: &'a [&'a StarCache]) -> Self {
        Self::Layered { layers }
    }
}

/// A catalog star with epoch-corrected sky position.
#[derive(Clone, Copy, Debug)]
pub struct CatalogStar {
    /// Right ascension, degrees (epoch-corrected).
    pub ra: f64,
    /// Declination, degrees (epoch-corrected).
    pub dec: f64,
    /// Apparent magnitude (catalog native band).
    pub mag: f32,
}

/// Centroid refinement mode for the detection stage.
///
/// Controls whether star positions come from a fitted star profile (a Moffat
/// fit in `rustafits`) or from the detector's own centroids. The fit costs time
/// per star and is meant for a more precise WCS.
///
/// The default is [`CentroidRefinement::Off`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CentroidRefinement {
    /// The detector's intensity-weighted centroids. No extra cost.
    #[default]
    Off,
    /// PSF refinement via Moffat LM fit (7-parameter, fixed β=3).
    ///
    /// After `detect_fast`, each star with SNR≥10 gets a Moffat fit on a
    /// stamp window. Per-star gates (non-physical parameters, centre shift
    /// > 2 px) fall back to the detector's centroid. Global field gates (median
    /// FWHM < 1.5 px OR median SNR < 10) disable refinement for the whole
    /// frame and revert to the detector's centroids.
    Auto,
}

/// What is known about the frame before the solve. With every field `None` the
/// solve is blind.
///
/// The solver does not read these from the file's header: the caller does. The
/// position counts only when both `ra` and `dec` are given.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveHints {
    /// Approx field-centre RA, degrees.
    pub ra: Option<f64>,
    /// Approx field-centre Dec, degrees.
    pub dec: Option<f64>,
    /// Approx field of view along the longer side, degrees. Ignored when
    /// `pixel_scale_arcsec` is given.
    pub fov_deg: Option<f64>,
    /// Approx pixel scale, arcsec/px.
    pub pixel_scale_arcsec: Option<f64>,
    /// Search radius around (`ra`, `dec`), degrees. `None` means 10. Without a
    /// position it does nothing.
    pub search_radius_deg: Option<f64>,
    /// Observation epoch (Julian year, e.g. 2024.04) used to propagate catalog
    /// proper motions from the catalog epoch (Gaia 2016.0) to when the frame
    /// was shot. `None` means 2024.04. Pass the frame's DATE-OBS.
    pub epoch: Option<f64>,
}

/// Solver tuning. The defaults are what the command line uses and what the
/// crate's benchmarks run with.
#[derive(Clone, Debug)]
pub struct SolveConfig {
    /// Continuous quad-ratio tolerance for quad matching.
    pub quad_tolerance: f64,
    /// Faintest catalog magnitude (Gaia G) the solver reads. Default 19.
    pub catalog_mag_limit: f32,
    /// Fit SIP distortion after the linear solve (precise WCS).
    pub fit_sip: bool,
    /// SIP polynomial order when `fit_sip` (2 or 3).
    pub sip_order: u8,
    /// Log a per-stage timing breakdown at the end of a solve, for profiling.
    /// Default `false`.
    pub print_timing: bool,
    /// Use the Bayesian log-odds seed pre-filter (D. Lang, D. W. Hogg,
    /// K. Mierle, M. Blanton, S. Roweis, AJ 139, 1782-1800 (2010),
    /// arXiv:0910.2233, §2.4; the paper of [`crate::verify`]). Default `true`.
    /// When `false`, an inlier floor of 5 % of the catalog stars in the field
    /// takes its place, which refuses valid solves in dense fields. The decision on the final WCS
    /// ([`SolveConfig::accept_log10_odds`]) applies on both paths.
    pub use_bayesian_verify: bool,
    /// Bayesian log-odds threshold of the seed pre-filter (not of the
    /// decision). Default `log(1e6) ≈ 13.8`. See
    /// [`crate::verify::DEFAULT_LOG_ODDS_MIN`].
    pub log_odds_threshold: f64,
    /// Distractor fraction `d` of the same mixture: the share of image stars
    /// with no catalog counterpart. Used by the seed pre-filter and the
    /// decision. Default `0.25`. See [`crate::verify::DEFAULT_DISTRACTOR_FRACTION`].
    pub distractor_fraction: f64,
    /// The decision's bar, `log10` of the Bayes factor of the final WCS over
    /// the image stars (posterior odds 10^3 over a prior of 10^-6).
    /// It rises by one decade per decade of hypotheses beyond 10^6 verified in
    /// the solve ([`crate::verify::required_log10_odds`]). Default
    /// [`verify::ACCEPT_LOG10_ODDS`] = 9.
    pub accept_log10_odds: f64,
    /// Fewest linear inliers (`final_inliers`: verification stars within the
    /// tolerance of a detection on the refit linear WCS, counted per catalog
    /// star, so two catalog stars may share one detection) for a candidate to
    /// reach the decision when it is found. One with fewer is kept: when the
    /// search ends with nothing, it is refitted and decided on a list deep
    /// enough for the frame, whatever its count was. It is not a floor on
    /// [`SolveSolution::matched_stars`], which counts one-to-one on the final
    /// WCS; the acceptance gate (`accept`) judges that count. Default 6.
    pub min_final_inliers: usize,
    /// Minimum bright-cache cone stars before the quad-matching path
    /// falls back to the deep cache for the same cone. Only honoured
    /// when a bright sub-catalog is configured ([`Caches::tiered`]) — or,
    /// in [`Caches::layered`] mode, the base-layer cone before the union
    /// fallback. Default `30` — enough for
    /// `minimum_quads = 3 + n/140` to clear with ~5-7 quads. Set to
    /// `0` to never fall back (trust the bright cache absolutely);
    /// set to `usize::MAX` to always fall back (effectively disabling
    /// the bright path).
    pub bright_fallback_threshold: usize,
    /// When a solve with a position hint fails, look for the right scale before
    /// giving the position up: first at the scale of the failed search's best
    /// candidate, then over a band around the scale hint
    /// (`b2_scale_lo_factor` to `b2_scale_hi_factor`). Default `true`.
    pub scale_fallback_enabled: bool,
    /// Fewest inliers the failed search's best candidate needs for its scale to
    /// be tried. Default `2`. Low is safe: the retry must pass full
    /// verification, so a wrong estimate only costs one extra pass.
    pub b1_min_inliers: usize,
    /// Lower end of the scale band, as a factor of the scale hint. Default
    /// `0.125`: covers focal-length-as-aperture errors, which always make the true scale
    /// finer than the hint.
    pub b2_scale_lo_factor: f64,
    /// Upper end of the scale band, as a factor of the scale hint. Default `2.0`.
    pub b2_scale_hi_factor: f64,
    /// Without a quad index, search the whole sky place by place, which takes from seconds to
    /// minutes and gigabytes of memory. Default `true`. When `false`, a solve that is given no index
    /// looks around the position hint only; without a position, or when nothing is found there, it
    /// ends with a [`SolveFailure`]. With an index the field changes nothing.
    pub whole_sky_without_index: bool,
    /// Whether the whole sky may be searched place by place at all, with an index or without.
    /// Default `true`: after an index that found nothing the widest field sizes (6° and up) are still
    /// looked for over the whole sky, which can take gigabytes of memory. When `false` that never
    /// happens: a solve without a position ends with a [`SolveFailure`] as soon as the index has found
    /// nothing, and one without an index too, whatever [`whole_sky_without_index`] says. The search
    /// around a position hint is the same.
    ///
    /// [`whole_sky_without_index`]: SolveConfig::whole_sky_without_index
    pub walk_whole_sky: bool,
    /// PSF centroid refinement mode for the detection stage.
    ///
    /// Default [`CentroidRefinement::Off`]. Set to [`CentroidRefinement::Auto`]
    /// for the precise profile (Moffat-fitted centroids).
    /// When [`CentroidRefinement::Auto`] is chosen but the global field gates
    /// reject refinement (undersampled FWHM < 1.5 px, or median SNR < 10),
    /// the solver logs a warning and uses the detector's centroids instead.
    pub centroid_refinement: CentroidRefinement,
    /// Seed of the random generator behind the PROSAC step, which runs only on
    /// weak candidates. A fixed seed makes repeated solves of one frame
    /// identical.
    ///
    /// Default `0x5F3759DF_5F3759DF` (an arbitrary non-zero constant).
    pub ransac_seed: u64,
    /// Inlier tolerance of [`register_with_config`], arcseconds. `None` means a
    /// fixed 4 px. When set, the pixel tolerance is derived from the
    /// reference WCS pixel scale and clamped to [1.0, 12.0] px.
    pub register_inlier_tol_arcsec: Option<f64>,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            quad_tolerance: 0.007,
            catalog_mag_limit: 19.0,
            fit_sip: true,
            sip_order: 3,
            print_timing: false,
            use_bayesian_verify: true,
            log_odds_threshold: verify::DEFAULT_LOG_ODDS_MIN,
            distractor_fraction: verify::DEFAULT_DISTRACTOR_FRACTION,
            accept_log10_odds: verify::ACCEPT_LOG10_ODDS,
            min_final_inliers: orchestrate::MIN_ABSOLUTE_INLIERS,
            bright_fallback_threshold: 30,
            scale_fallback_enabled: true,
            b1_min_inliers: 2,
            b2_scale_lo_factor: 0.125,
            b2_scale_hi_factor: 2.0,
            whole_sky_without_index: true,
            walk_whole_sky: true,
            centroid_refinement: CentroidRefinement::Off,
            ransac_seed: 0x5F3759DF_5F3759DF,
            register_inlier_tol_arcsec: None,
        }
    }
}

/// The result of a successful solve.
#[derive(Clone, Debug)]
pub struct SolveSolution {
    /// The WCS: CD matrix and tangent point, with SIP distortion when a fit was
    /// kept. Its reference pixel `wcs.crpix` is the image centre. `wcs.crval`
    /// is the sky there before distortion; with SIP the constant terms can
    /// shift it by a few pixels, so take the exact centre from
    /// `wcs.pixel_to_sky(wcs.crpix.0, wcs.crpix.1)`. Evaluate the WCS with [`WcsSolution::pixel_to_sky`] and
    /// [`WcsSolution::sky_to_pixel`].
    pub wcs: WcsSolution,
    /// Plate scale at the frame's middle, arcsec per pixel: the geometric mean of the
    /// two axes ([`WcsSolution::pixel_scale_arcsec`]). Constant across the field — the
    /// per-position scale variation due to SIP is not captured here.
    pub pixel_scale_arcsec: f64,
    /// Field rotation, degrees in `[0, 360)`
    /// ([`WcsSolution::field_rotation_deg`]).
    pub field_rotation_deg: f64,
    /// Stars matched within 1σ (`tol_px`) of a verification star on the final
    /// (SIP) WCS, one image star per catalog star.
    pub matched_stars: usize,
    /// Stars the detector listed, before the solver's own selection. The solver
    /// asks for at most 600, so a rich field reads 600 here.
    pub total_detected: usize,
    /// RMS of inlier residuals in image pixels. If SIP was applied, this is
    /// the post-SIP RMS; otherwise it is the linear-fit RMS.
    pub rms_residual_px: f64,
    /// Same as `rms_residual_px`, expressed in arcsec
    /// (`rms_residual_px * pixel_scale_arcsec`).
    pub rms_residual_arcsec: f64,
    /// `matched_stars / reference_stars_in_frame`: the share of the
    /// decision's in-frame reference stars that were found. A description,
    /// not a quality bar: on a sparse list it is near 1 for any match, so
    /// nothing gates on it; [`SolveSolution::log10_odds`] is the measure of
    /// confidence.
    pub inlier_ratio: f64,
    /// `log10` of the Bayes factor of the final WCS over the image stars (the
    /// decision's score, [`crate::verify::scan_log10_odds`]). At least
    /// [`SolveConfig::accept_log10_odds`] for every returned solution.
    pub log10_odds: f64,
    /// Catalog stars the decision compared the frame with: those that fall in
    /// the frame on the final WCS, down to G 12, or deeper (G 14, then
    /// [`SolveConfig::catalog_mag_limit`]) when the brighter ones are too few.
    pub reference_stars_in_frame: usize,
    /// Hypotheses verified so far in this solve, this one included, across
    /// every pass and retry. More than 10^6 raise the decision's bar.
    pub hypotheses_verified: usize,
    /// Identifier of the catalog. Always `"gaia_dr3"` today, whatever the
    /// opened files were built from.
    pub catalog_used: String,
    /// Solver-implementation identifier (e.g. `"solvemyastro"`). Opaque
    /// string; do not parse — it is for human-facing diagnostic logging.
    pub algorithm: String,
    /// Wall-clock time of the search that succeeded, milliseconds, reading the
    /// file and detecting stars included. Earlier searches of the same call that
    /// found nothing are not in it.
    pub solve_time_ms: u64,
    /// Median fitted PSF FWHM across PSF-refined stars (pixels).
    /// `Some(fwhm)` only when [`SolveConfig::centroid_refinement`] is
    /// [`CentroidRefinement::Auto`] and the global field gates accepted
    /// refinement. `None` when refinement is off or the field was rejected
    /// by the undersampled/low-SNR gate.
    pub psf_fwhm_px: Option<f64>,
}

/// B1: decide the scale to retry at, given a failed attempt. Returns the
/// recovered `best_attempt` scale only when it is physically plausible, backed
/// by enough inliers, and meaningfully different from the supplied hint (so we
/// don't re-search where step A already did). Correctness-safe: the caller's
/// retry must still pass full verification.
fn harvest_scale(
    failure: &SolveFailure,
    min_inliers: usize,
    supplied_scale_arcsec: Option<f64>,
) -> Option<f64> {
    let ba = failure.best_attempt.as_ref()?;
    let s = ba.scale_arcsec_per_px;
    if !s.is_finite() || s < 0.05 || s > 120.0 {
        return None;
    }
    if ba.inliers < min_inliers {
        return None;
    }
    if let Some(hint) = supplied_scale_arcsec {
        if hint > 0.0 && (s - hint).abs() / hint <= 0.15 {
            return None;
        }
    }
    Some(s)
}

/// B2: derive the bounded scale band `[lo, hi]` (arcsec/px) from the supplied
/// hint. Returns `None` when no scale hint was given — step A already ran the
/// full position-constrained ladder in that case, so a sweep adds nothing.
fn b2_bounds(hints: &SolveHints, cfg: &SolveConfig) -> Option<(f64, f64)> {
    let hint = hints.pixel_scale_arcsec?;
    if !hint.is_finite() || hint <= 0.0 {
        return None;
    }
    Some((hint * cfg.b2_scale_lo_factor, hint * cfg.b2_scale_hi_factor))
}

/// Solve an image to a WCS with SIP distortion.
///
/// `image` is the path of a FITS or XISF file. The solver detects its stars,
/// makes groups of four (quads), looks for the same shapes among the catalog's
/// stars over the sky and the scales the hints leave open, fits a WCS and
/// checks it against the catalog. A solution is returned only when the odds
/// that it is no chance alignment reach [`SolveConfig::accept_log10_odds`].
///
/// # Retries
///
/// When a search around a position (`ra` and `dec` both given) finds nothing,
/// these follow, each only if the one before failed:
///
/// 1. the same search on every detection, elongated ones included, for a frame
///    whose stars trail alike;
/// 2. the scale-recovery steps of [`SolveConfig::scale_fallback_enabled`];
/// 3. a search of the whole sky with the scale hint kept. It covers the hint's
///    field of view, up to 5 times wider and up to 5 times finer, the finer ones
///    no further than about 0.57° (the end of a search without hints).
///
/// None follows a refusal that no hint can change: an unreadable file, too few
/// stars, streaks.
///
/// The last step still trusts the scale hint: when both hints may be wrong, leave
/// them out. The retries take from seconds to minutes; a caller that must not
/// wait sets `cancel`.
///
/// # Cancelling
///
/// Set the flag `cancel` points to, from any thread: the solver stops at its
/// next check, between groups of trials, and returns an error. Pass `None` when
/// that is not needed.
///
/// # Errors
///
/// - The file cannot be read, or fewer than 4 usable stars were found.
/// - The stars are streaks: of at least 100 detections, 90 % or more were too
///   elongated or too faint to use.
/// - The search found nothing: the error downcasts to [`SolveFailure`], which
///   carries the reason and the best attempt.
/// - The solve was cancelled. When that happens during a retry, the error is the
///   one the first search ended with.
pub fn solve(
    image: &Path,
    hints: &SolveHints,
    caches: &Caches<'_>,
    cfg: &SolveConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<SolveSolution> {
    solve_with_index(image, hints, caches, &[], cfg, cancel)
}

/// [`solve`] with quad indexes ([`QuadIndex`], e.g. a base pack and an
/// optional narrow-field pack). When the hints leave the position or the
/// scale open (blind, position-only, scale-only), the indexes are searched
/// first: their cost does not grow with the sky area or scale range left to
/// cover. A frame with both hints is searched around its position first, exactly as with [`solve`].
///
/// # Retries
///
/// When the search around a position finds nothing, on the round stars and then on every
/// detection, the indexes are asked, over the whole sky, from the scale hint divided by 5
/// to the hint multiplied by 5. The scale steps of [`SolveConfig::scale_fallback_enabled`]
/// follow only for a field of view under the narrowest one the indexes serve
/// ([`QuadIndex::min_fov_deg`]).
///
/// The sky itself is searched after an empty index only at field sizes of 6° and wider, and
/// only when the hints' own field is that wide or no scale is given. With
/// [`SolveConfig::walk_whole_sky`] off it is not searched at all.
pub fn solve_with_index(
    image: &Path,
    hints: &SolveHints,
    caches: &Caches<'_>,
    indexes: &[&QuadIndex],
    cfg: &SolveConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<SolveSolution> {
    solve_with_index_stats(image, hints, caches, indexes, cfg, cancel, &orchestrate::SolveStats::new())
}

/// [`solve_with_index`] that also returns the verify trace of every candidate
/// of every step, in the order they were verified; on a success the last one
/// is the accepted candidate's. For benchmarks; not a stable API.
#[doc(hidden)]
pub fn solve_traced(
    image: &Path,
    hints: &SolveHints,
    caches: &Caches<'_>,
    indexes: &[&QuadIndex],
    cfg: &SolveConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> (Result<SolveSolution>, Vec<diag::VerifyTrace>) {
    let stats = orchestrate::SolveStats::new();
    let result = solve_with_index_stats(image, hints, caches, indexes, cfg, cancel, &stats);
    (result, stats.take_verifies())
}

/// The steps of [`solve_with_index`], counting every hypothesis once into
/// `stats` (one count for both searches of step A and steps B1, B2 and C).
fn solve_with_index_stats(
    image: &Path,
    hints: &SolveHints,
    caches: &Caches<'_>,
    indexes: &[&QuadIndex],
    cfg: &SolveConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    stats: &orchestrate::SolveStats,
) -> Result<SolveSolution> {
    // The file is read and its stars are found once, for every step below. No
    // hint changes them, so a refusal here (unreadable, too few stars, streaks)
    // is the answer.
    let det = orchestrate::Detected::read(image, cfg)?;
    let round = orchestrate::PoolStars::select(&det, select::Pool::Round)?;
    let search = |stars: &orchestrate::PoolStars, hints: &SolveHints, scale_bounds| {
        orchestrate::solve_inner(&det, stars, hints, caches, indexes, cfg, cancel, scale_bounds, stats)
    };

    // Step A — hinted (or blind) solve.
    let result = search(&round, hints, None);
    if result.is_ok() {
        return result;
    }

    let has_position = hints.ra.is_some() || hints.dec.is_some();
    let cancelled = || cancel
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
        .unwrap_or(false);
    let has_index = !indexes.is_empty();

    // Step A once more, on every detection: a frame's own trail is common to
    // its stars and moves none against the others, so its elongated stars match
    // the catalog as round ones do, and the shape cut may have dropped most of
    // them. Around a position only, and only after a search that found nothing.
    // When the cut dropped none, it would be the same search again. Before the
    // steps below, whose answers rest on the round stars alone: on a trailed frame
    // those are few, and so is what they match.
    let searched = result.as_ref().err().is_some_and(|e| e.is::<SolveFailure>());
    if searched && hints.ra.is_some() && hints.dec.is_some() && !cancelled() {
        if let Ok(all) = orchestrate::PoolStars::select(&det, select::Pool::All) {
            if !all.same_stars(&round) {
                tracing::warn!("hinted solve failed — retrying on every detection, the elongated ones among them");
                if let Ok(sol) = search(&all, hints, None) {
                    return Ok(sol);
                }
            }
        }
    }

    // Step C — the position prior cleared, the scale kept: the whole sky.
    let whole_sky = || {
        if !has_position || cancelled() {
            return None;
        }
        tracing::warn!(
            "hinted solve failed — retrying with the position prior cleared (blind position, scale kept)"
        );
        let blind_hints = SolveHints { ra: None, dec: None, ..*hints };
        search(&round, &blind_hints, None).ok()
    };

    // An index answers for the whole sky in less time than the scale steps, so with one
    // step C comes before them.
    if has_index {
        if let Some(sol) = whole_sky() {
            return Ok(sol);
        }
    }

    // Scale-recovery fallback (B1 harvest, then B2 bounded sweep) — position
    // kept. Only fires after step A failed, so correctly-hinted frames pay
    // nothing. Each retry must still pass full verification. An index has
    // looked at every scale of a field it serves, or at every scale there is
    // when none is given.
    let index_serves = has_index
        && det
            .hinted_fov_deg(hints)
            .is_none_or(|fov| fov >= orchestrate::narrowest_served_deg(indexes));
    if cfg.scale_fallback_enabled && has_position && !index_serves && !cancelled() {
        // B1 — retry once at the scale recovered from step A's best attempt.
        let harvested = result
            .as_ref()
            .err()
            .and_then(|e| e.downcast_ref::<SolveFailure>())
            .and_then(|f| harvest_scale(f, cfg.b1_min_inliers, hints.pixel_scale_arcsec));
        if let Some(scale) = harvested {
            tracing::warn!(
                scale_arcsec_px = scale,
                "hinted solve failed — retrying at recovered scale (position kept)"
            );
            let b1_hints = SolveHints {
                pixel_scale_arcsec: Some(scale),
                fov_deg: None,
                ..*hints
            };
            if let Ok(sol) = search(&round, &b1_hints, None) {
                return Ok(sol);
            }
        }

        // B2 — bounded scale sweep at the known position.
        if !cancelled() {
            if let Some((lo, hi)) = b2_bounds(hints, cfg) {
                tracing::warn!(
                    scale_lo_arcsec_px = lo,
                    scale_hi_arcsec_px = hi,
                    "hinted solve failed — retrying with bounded scale sweep (position kept)"
                );
                let sweep_hints = SolveHints {
                    pixel_scale_arcsec: None,
                    fov_deg: None,
                    ..*hints
                };
                if let Ok(sol) = search(&round, &sweep_hints, Some((lo, hi))) {
                    return Ok(sol);
                }
            }
        }
    }

    if !has_index && cfg.whole_sky_without_index && cfg.walk_whole_sky {
        if let Some(sol) = whole_sky() {
            return Ok(sol);
        }
    }

    // All rungs failed — surface step A's original (richest) error, carrying the
    // counts and the verify traces of every step. The class and message are the
    // refusal of the strongest candidate (the highest finite score) of any step.
    let mut result = result;
    if let Err(e) = result.as_mut() {
        if let Some(f) = e.downcast_mut::<SolveFailure>() {
            f.hypotheses_verified = stats.hypotheses();
            f.prefilter_passed = stats.prefilter_passed();
            f.verifies = stats.verifies_snapshot();
            if let Some((class, message)) = diag::strongest_refusal(&f.verifies) {
                f.class = class;
                f.message = message;
            }
        }
    }
    result
}


#[cfg(test)]
mod fallback_config_tests {
    use super::SolveConfig;

    #[test]
    fn solve_config_defaults_carry_the_decision() {
        let c = SolveConfig::default();
        assert_eq!(c.accept_log10_odds, crate::verify::ACCEPT_LOG10_ODDS);
        assert_eq!(c.accept_log10_odds, 9.0);
        assert_eq!(c.min_final_inliers, 6);
    }

    #[test]
    fn scale_fallback_defaults() {
        let c = SolveConfig::default();
        assert!(c.scale_fallback_enabled);
        assert!(c.whole_sky_without_index);
        assert!(c.walk_whole_sky);
        assert_eq!(c.b1_min_inliers, 2);
        assert_eq!(c.b2_scale_lo_factor, 0.125);
        assert_eq!(c.b2_scale_hi_factor, 2.0);
    }
}

#[cfg(test)]
mod harvest_tests {
    use super::harvest_scale;
    use crate::diag::{BestAttempt, FailureClass, SolveFailure};

    fn failure_with(scale: f64, inliers: usize) -> SolveFailure {
        SolveFailure {
            class: FailureClass::VerifyGap { best: inliers, required: 6 },
            message: String::new(),
            hypotheses_verified: 0,
            prefilter_passed: 0,
            verifies: Vec::new(),
            best_attempt: Some(BestAttempt {
                pass_balance: true, pass_idx: 1, rung_idx: 4, rung_total: 6,
                seed_ra: 36.7, seed_dec: 60.8, scale_arcsec_per_px: scale,
                cat_in_fov: 237, inliers, required: 6, rms_px: 0.0,
                seed_rms_px: 2.7, log_odds: 12.9,
                dist_from_truth_deg: None, scale_ratio_to_truth: None,
            }),
        }
    }

    #[test]
    fn harvests_when_scale_diverges_and_inliers_ok() {
        // true 0.879 vs supplied 3.52 (4x) -> harvest.
        assert_eq!(harvest_scale(&failure_with(0.879, 2), 2, Some(3.52)), Some(0.879));
    }
    #[test]
    fn rejects_low_inliers() {
        assert_eq!(harvest_scale(&failure_with(0.879, 1), 2, Some(3.52)), None);
    }
    #[test]
    fn rejects_when_scale_matches_hint() {
        // recovered scale within 15% of the supplied hint -> A already searched there.
        assert_eq!(harvest_scale(&failure_with(3.50, 5), 2, Some(3.52)), None);
    }
    #[test]
    fn rejects_unphysical_scale() {
        assert_eq!(harvest_scale(&failure_with(0.0, 5), 2, Some(3.52)), None);
        assert_eq!(harvest_scale(&failure_with(500.0, 5), 2, Some(3.52)), None);
    }
}

#[cfg(test)]
mod b2_bounds_tests {
    use super::b2_bounds;
    use crate::{SolveConfig, SolveHints};

    #[test]
    fn bounds_from_pixel_scale_hint() {
        let cfg = SolveConfig::default(); // ÷8 .. ×2
        let hints = SolveHints { pixel_scale_arcsec: Some(3.52), ..Default::default() };
        let (lo, hi) = b2_bounds(&hints, &cfg).expect("bounds");
        assert!((lo - 3.52 * 0.125).abs() < 1e-9);
        assert!((hi - 3.52 * 2.0).abs() < 1e-9);
    }
    #[test]
    fn none_when_no_scale_hint() {
        // No scale hint -> step A already ran the full position-constrained
        // ladder, so B2 adds nothing.
        let cfg = SolveConfig::default();
        let hints = SolveHints { ra: Some(1.0), dec: Some(2.0), ..Default::default() };
        assert_eq!(b2_bounds(&hints, &cfg), None);
    }
}
