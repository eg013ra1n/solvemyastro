//! Star selection for the quad-building pool.
//!
//! # Algorithm
//!
//! 1. Discard detections elongated past [`MAX_ECCENTRICITY`] ([`Pool::Round`];
//!    the hinted retry on every detection, [`Pool::All`], keeps them).
//! 2. Discard detections whose `snr ≤ SNR_THRESHOLD` (= 10.0).
//! 3. Rank survivors by SNR descending (brightest first).
//! 4. Cap at the pool-size ceiling (default 600).
//!
//! `FastStar.snr` (rustafits `detect_fast`) is the aperture-photometry
//! signal-to-noise ratio with background noise already folded in, so the
//! aperture-SNR rank inherently demotes extended structure — no separate
//! HFD gate is needed for this pool.

/// SNR floor below which a detection is treated as noise.
const SNR_THRESHOLD: f32 = 10.0;

/// Largest eccentricity a detection may have and still be quad material.
///
/// A star is round; a trailed one is a streak whose centroid marks the middle
/// of a line rather than a catalogue position, so quads built on such points
/// match nothing real — and the solver, unable to match them at the true
/// scale, walks its autoFOV ladder until something "fits" at a wildly wrong
/// one. Measured on wind-shaken frames (2026-09-05): 98–99 % of their
/// detections exceed 0.8, against 8–10 % on healthy frames and on trailed
/// frames that still solve correctly, so the cut empties the pool exactly on
/// the frames that have nothing to offer and barely touches the rest.
///
/// A frame between the two, its stars trailed alike, loses many good stars
/// here. When the hinted search finds nothing on what is left, it runs once
/// more on every detection ([`Pool::All`]).
///
/// Read from `FastStar::eccentricity`, which the detector measures from
/// second moments for EVERY detection. The per-axis σ of the PSF fit cannot
/// serve here: on those same frames the fit declines almost every star,
/// leaving σ at zero precisely when the shape matters most.
pub const MAX_ECCENTRICITY: f32 = 0.8;

/// Is this detection shaped like a star rather than a streak?
fn is_pointlike(eccentricity: f32) -> bool {
    eccentricity <= MAX_ECCENTRICITY
}

/// Which detections a search may match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pool {
    /// Those shaped like stars ([`MAX_ECCENTRICITY`]).
    Round,
    /// Every detection, whatever its shape: one retry around a position. A
    /// frame whose stars trail alike moves none of them against the others, so
    /// its elongated stars match the catalog as round ones do.
    All,
}

impl Pool {
    fn keeps(self, eccentricity: f32) -> bool {
        self == Pool::All || is_pointlike(eccentricity)
    }
}

/// Select the quad-building star pool from raw `detect_fast` detections.
///
/// Steps:
/// 1. Discard any star with `snr ≤ SNR_THRESHOLD`.
/// 2. Rank survivors by SNR descending (brightest first).
/// 3. Return at most `max` stars as `(x, y)` image positions (`f64`).
///
/// # Parameters
///
/// - `stars` — raw detections from `astroimage::ImageAnalyzer::detect_fast`.
///   Each element must expose `.snr: f32`, `.x: f32`, `.y: f32`.
/// - `max` — pool-size ceiling (default via [`DEFAULT_MAX`]).
///
/// # Returns
///
/// `Vec<(f64, f64)>` of selected star positions, SNR-ordered, length ≤ `max`.
///
/// # Examples
///
/// ```
/// // (No external dep in doctest — just show the contract.)
/// use solvemyastro::select::select_stars_for_quads;
///
/// struct FakeStar { x: f32, y: f32, snr: f32 }
///
/// let raw = vec![
///     FakeStar { x: 10.0, y: 20.0, snr: 50.0 },
///     FakeStar { x: 30.0, y: 40.0, snr: 5.0 },   // below threshold
///     FakeStar { x: 50.0, y: 60.0, snr: 200.0 },
/// ];
///
/// let pool = select_stars_for_quads(&raw, 600,
///     |s: &FakeStar| (s.x, s.y, s.snr));
///
/// assert_eq!(pool.len(), 2);                      // low-SNR dropped
/// assert!(pool[0].0 == 50.0_f64);                 // highest SNR first
/// ```
pub fn select_stars_for_quads<T, F>(stars: &[T], max: usize, accessor: F) -> Vec<(f64, f64)>
where
    F: Fn(&T) -> (f32, f32, f32), // (x, y, snr)
{
    // Gate: keep only SNR > threshold.
    let mut passing: Vec<(f32, f32, f32)> = stars
        .iter()
        .map(|s| accessor(s))
        .filter(|&(_, _, snr)| snr > SNR_THRESHOLD)
        .collect();

    // Rank by SNR descending (brightest first).
    passing.sort_unstable_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    // Cap at max and convert to f64 positions.
    passing
        .into_iter()
        .take(max)
        .map(|(x, y, _snr)| (x as f64, y as f64))
        .collect()
}

/// Default pool-size ceiling.
pub const DEFAULT_MAX: usize = 600;

/// Convenience wrapper for `astroimage::FastStar`.
///
/// Call this when you have a `&[astroimage::FastStar]` — it wires the
/// accessor for you.  The `astroimage` dep is always present (rustafits path
/// dep), so no feature gate is needed.
///
/// ```ignore
/// use solvemyastro::select::select_fast_stars;
/// let pool = select_fast_stars(&result.stars, solvemyastro::select::DEFAULT_MAX);
/// ```
pub fn select_fast_stars(
    stars: &[astroimage::FastStar],
    max: usize,
) -> Vec<(f64, f64)> {
    select_pool(stars, max, Pool::Round)
}

/// [`select_fast_stars`] over the given [`Pool`].
pub(crate) fn select_pool(
    stars: &[astroimage::FastStar],
    max: usize,
    pool: Pool,
) -> Vec<(f64, f64)> {
    let kept: Vec<&astroimage::FastStar> =
        stars.iter().filter(|s| pool.keeps(s.eccentricity)).collect();
    select_stars_for_quads(&kept, max, |s: &&astroimage::FastStar| (s.x, s.y, s.snr))
}

/// Select the quad-building star pool from `detect_fast` detections, returning
/// per-star centroid σ alongside positions.  Used by the precise SIP path to
/// supply inverse-variance weights to [`crate::sip::fit_sip_annealed`].
///
/// Applies the same SNR gate and ranking as [`select_fast_stars`].  The
/// returned tuple is `(x, y, σx, σy)` in pixels.  `σx`/`σy` mirror
/// `FastStar::sx`/`sy` — they are `0.0` when the star was not PSF-refined
/// (i.e. refinement is off or the per-star gate fired); `fit_sip_annealed`
/// treats `0` / non-finite σ as "unknown" and applies uniform weight for that
/// star.
///
/// # Contract
///
/// The returned `Vec` is **always the same length and in the same order** as
/// the companion `Vec<(f64,f64)>` produced by calling `select_fast_stars` on
/// the same `stars` slice with the same `max`.  Callers that need both can
/// call this function and build the position slice with `.map(|(x,y,_,_)| (x,y))`.
pub fn select_fast_stars_with_sigma(
    stars: &[astroimage::FastStar],
    max: usize,
) -> Vec<(f64, f64, f64, f64)> {
    // Gate: keep only SNR > threshold, same predicate as select_fast_stars.
    let mut passing: Vec<(f32, f32, f32, f32, f32)> = stars
        .iter()
        .filter(|s| is_pointlike(s.eccentricity))
        .map(|s| (s.x, s.y, s.snr, s.sx, s.sy))
        .filter(|&(_, _, snr, _, _)| snr > SNR_THRESHOLD)
        .collect();

    // Rank by SNR descending — byte-identical ordering to select_fast_stars.
    passing.sort_unstable_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    passing
        .into_iter()
        .take(max)
        .map(|(x, y, _snr, sx, sy)| (x as f64, y as f64, sx as f64, sy as f64))
        .collect()
}

/// Select the quad-building star pool, returning refined positions, pass-1
/// positions, and per-star centroid σ in the same SNR-ranked order.
///
/// Used by the Phase-4 compare-and-keep-better guard in the precise profile.
/// The returned tuple is `(refined_x, refined_y, raw_x, raw_y, σx, σy)`.
///
/// `raw_x`/`raw_y` mirror `FastStar::raw_x`/`raw_y` — the pass-1
/// (intensity-weighted) centroid, always set regardless of whether refinement
/// fired.  When refinement is off or the per-star gate rejected the fit,
/// `raw_x == refined_x` and `raw_y == refined_y`.
///
/// # Contract
///
/// The returned `Vec` is **always the same length and in the same order** as
/// the slice produced by `select_fast_stars_with_sigma` with the same
/// `stars`/`max`.  The SNR gate and ranking are byte-identical.
pub fn select_fast_stars_with_raw(
    stars: &[astroimage::FastStar],
    max: usize,
) -> Vec<(f64, f64, f64, f64, f64, f64)> {
    select_pool_with_raw(stars, max, Pool::Round)
}

/// [`select_fast_stars_with_raw`] over the given [`Pool`]: same length and
/// order as [`select_pool`] with the same arguments.
pub(crate) fn select_pool_with_raw(
    stars: &[astroimage::FastStar],
    max: usize,
    pool: Pool,
) -> Vec<(f64, f64, f64, f64, f64, f64)> {
    // Gate: keep only SNR > threshold, same predicate as select_fast_stars.
    // Carry: (x, y, snr, raw_x, raw_y, sx, sy).
    let mut passing: Vec<(f32, f32, f32, f32, f32, f32, f32)> = stars
        .iter()
        .filter(|s| pool.keeps(s.eccentricity))
        .map(|s| (s.x, s.y, s.snr, s.raw_x, s.raw_y, s.sx, s.sy))
        .filter(|&(_, _, snr, _, _, _, _)| snr > SNR_THRESHOLD)
        .collect();

    // Rank by SNR descending — byte-identical ordering to the other selectors.
    passing.sort_unstable_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    passing
        .into_iter()
        .take(max)
        .map(|(x, y, _snr, rx, ry, sx, sy)| {
            (x as f64, y as f64, rx as f64, ry as f64, sx as f64, sy as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct S {
        x: f32,
        y: f32,
        snr: f32,
    }

    fn acc(s: &S) -> (f32, f32, f32) {
        (s.x, s.y, s.snr)
    }

    /// A detection whose two axes disagree is a streak, not a star: its
    /// centroid does not mark a catalogue position, so quads built on it match
    /// nothing real. Measured on wind-shaken frames (2026-09-05): 49–76 % of
    /// their detections have an axis ratio over 2, against 0–1 % on healthy
    /// frames — and the solver "solved" them at 16–193× the header's pixel
    /// scale, writing astrometry that is pure fiction.
    #[test]
    fn elongated_detections_are_not_quad_material() {
        assert!(is_pointlike(0.0), "a perfectly round star stays");
        assert!(is_pointlike(0.5), "ordinary seeing stays — healthy frames sit near 0.5");
        assert!(is_pointlike(0.7), "a trailed frame that still solves sits here");
        assert!(is_pointlike(0.8), "exactly at the limit stays");
        assert!(!is_pointlike(0.81), "past the limit is a streak");
        assert!(!is_pointlike(0.98), "where a wind-shaken frame's detections live");
    }

    /// The pool of every detection keeps the elongated ones the star-shaped pool drops, and its two selectors agree
    /// in length and order, as the star-shaped pool's do.
    #[test]
    fn every_detection_keeps_the_elongated_ones_in_one_order() {
        let star = |x: f32, snr: f32, eccentricity: f32| astroimage::FastStar {
            x, y: 1.0, raw_x: x, raw_y: 1.0, peak: 1.0, flux: 1.0, snr, eccentricity, sx: 0.0, sy: 0.0, fwhm: 0.0,
        };
        let stars = [star(1.0, 20.0, 0.3), star(2.0, 90.0, 0.95), star(3.0, 50.0, 0.88), star(4.0, 5.0, 0.2)];
        let xs = |pool| select_pool(&stars, 600, pool).iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(xs(Pool::Round), [1.0]);
        assert_eq!(xs(Pool::All), [2.0, 3.0, 1.0], "by SNR, the faint one still out");
        for pool in [Pool::Round, Pool::All] {
            let raw: Vec<f64> = select_pool_with_raw(&stars, 600, pool).iter().map(|p| p.0).collect();
            assert_eq!(raw, xs(pool));
        }
    }

    /// The moments are measured for every detection, so there is no "unknown"
    /// case to reason about — but a detector that reports nothing must not
    /// wipe the pool either.
    #[test]
    fn an_unmeasured_shape_reads_as_round() {
        assert!(is_pointlike(0.0), "a zero from a detector that skipped the moments");
    }

    #[test]
    fn snr_gate_filters_below_threshold() {
        let stars = vec![
            S { x: 1.0, y: 1.0, snr: 5.0 },   // below → dropped
            S { x: 2.0, y: 2.0, snr: 10.0 },  // equal → dropped (> not >=)
            S { x: 3.0, y: 3.0, snr: 10.1 },  // above → kept
            S { x: 4.0, y: 4.0, snr: 50.0 },  // above → kept
        ];
        let pool = select_stars_for_quads(&stars, 600, acc);
        assert_eq!(pool.len(), 2, "only SNR>10 pass the gate");
        // No star with x==1 or x==2 in pool.
        assert!(pool.iter().all(|&(x, _)| x > 2.0));
    }

    #[test]
    fn snr_ordering_descending() {
        let stars = vec![
            S { x: 10.0, y: 0.0, snr: 30.0 },
            S { x: 20.0, y: 0.0, snr: 100.0 },
            S { x: 30.0, y: 0.0, snr: 50.0 },
            S { x: 40.0, y: 0.0, snr: 11.0 },
        ];
        let pool = select_stars_for_quads(&stars, 600, acc);
        assert_eq!(pool.len(), 4);
        // Verify SNR descending by checking x order: 20,30,10,40
        assert_eq!(pool[0].0, 20.0, "highest SNR=100 first");
        assert_eq!(pool[1].0, 30.0, "SNR=50 second");
        assert_eq!(pool[2].0, 10.0, "SNR=30 third");
        assert_eq!(pool[3].0, 40.0, "SNR=11 last");
    }

    #[test]
    fn max_cap_respected() {
        let stars: Vec<S> = (0..100)
            .map(|i| S { x: i as f32, y: 0.0, snr: 100.0 + i as f32 })
            .collect();
        let pool = select_stars_for_quads(&stars, 10, acc);
        assert_eq!(pool.len(), 10, "pool capped at max=10");
    }

    #[test]
    fn max_cap_takes_highest_snr() {
        // 20 stars with SNR 11..30; cap at 5 → should be the 5 with highest SNR
        let stars: Vec<S> = (0..20)
            .map(|i| S { x: i as f32, y: 0.0, snr: 11.0 + i as f32 })
            .collect();
        let pool = select_stars_for_quads(&stars, 5, acc);
        assert_eq!(pool.len(), 5);
        // Highest 5 are SNR 30,29,28,27,26 → x = 19,18,17,16,15
        for (i, &(x, _)) in pool.iter().enumerate() {
            let expected_x = (19 - i) as f64;
            assert_eq!(x, expected_x, "rank {i}: expected x={expected_x}, got {x}");
        }
    }

    #[test]
    fn empty_input_returns_empty() {
        let stars: Vec<S> = vec![];
        let pool = select_stars_for_quads(&stars, 600, acc);
        assert!(pool.is_empty());
    }

    #[test]
    fn all_below_threshold_returns_empty() {
        let stars = vec![
            S { x: 1.0, y: 1.0, snr: 1.0 },
            S { x: 2.0, y: 2.0, snr: 9.9 },
        ];
        let pool = select_stars_for_quads(&stars, 600, acc);
        assert!(pool.is_empty());
    }

    #[test]
    fn positions_are_f64_upcast() {
        let stars = vec![S { x: 123.5, y: 456.7, snr: 50.0 }];
        let pool = select_stars_for_quads(&stars, 600, acc);
        assert_eq!(pool.len(), 1);
        assert!((pool[0].0 - 123.5_f64).abs() < 1e-4);
        assert!((pool[0].1 - 456.7_f64).abs() < 1e-4);
    }
}
