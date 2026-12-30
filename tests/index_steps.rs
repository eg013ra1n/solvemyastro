//! Which steps a solve takes with a quad index, and without one when the whole sky is not to be walked.
//! Synthetic frame, catalog and index: 1600 px at 3.5 arcsec/px, a field of 1.56 degrees.

mod common;

use std::path::PathBuf;

use common::frame::{events_of, sky, spot, write_fits, Event, Rng, DEC0, RA0, SIZE};
use solvemyastro::cache::build_cache;
use solvemyastro::index::{build_index, BuildParams};
use solvemyastro::{
    solve_with_index, Caches, QuadIndex, SolveConfig, SolveFailure, SolveHints, SolveSolution, StarCache, StarRecord,
};

const SCALE: f64 = 3.5;

struct Sky {
    _tmp: tempfile::TempDir,
    /// The frame of the catalog's field.
    frame: PathBuf,
    /// A frame of stars that are in no catalog.
    stranger: PathBuf,
    cache: StarCache,
    index: QuadIndex,
}

/// 600 stars over twice the frame's width, their catalog, and an index of fields from about 1.3 degrees.
fn synthetic_sky() -> Sky {
    let tmp = tempfile::tempdir().unwrap();
    let mut rng = Rng(154);
    let mut frames = Vec::new();
    let mut stars = Vec::new();
    for name in ["frame.fits", "stranger.fits"] {
        let mut img = vec![0.0; SIZE * SIZE];
        for k in 0..600 {
            let span = 2.0 * SIZE as f64;
            let (x, y) = (rng.unit() * span - SIZE as f64 / 2.0, rng.unit() * span - SIZE as f64 / 2.0);
            let mag = 7.0 + 4.0 * k as f64 / 600.0;
            spot(&mut img, x, y, 1.6, 1.6, 20000.0 * 10f64.powf(-0.4 * (mag - 7.0)));
            if frames.is_empty() {
                let (ra, dec) = sky(x, y, SCALE);
                stars.push(StarRecord { ra, dec, mag: mag as f32, pmra_mas_yr: 0.0, pmdec_mas_yr: 0.0 });
            }
        }
        let path = tmp.path().join(name);
        write_fits(&path, &img, &mut rng);
        frames.push(path);
    }
    build_cache(stars, &tmp.path().join("catalog"), 2016.0, |_| {}).unwrap();
    let cache = StarCache::open(&tmp.path().join("catalog")).unwrap();
    let params = BuildParams { min_depth: 6, max_depth: 7, stars_per_cell: 10, quads_per_cell: 8 };
    build_index(&[&cache], &tmp.path().join("index"), &params, |_| {}).unwrap();
    let index = QuadIndex::open(&tmp.path().join("index")).unwrap();
    let stranger = frames.pop().unwrap();
    Sky { _tmp: tmp, frame: frames.pop().unwrap(), stranger, cache, index }
}

/// A position hint `off` degrees north of the frame, and a scale hint `times` its scale.
fn hints(off: Option<f64>, times: Option<f64>) -> SolveHints {
    SolveHints {
        ra: off.map(|_| RA0),
        dec: off.map(|o| DEC0 + o),
        pixel_scale_arcsec: times.map(|t| SCALE * t),
        search_radius_deg: Some(1.0),
        ..Default::default()
    }
}

/// Athenaeum's way: the whole sky belongs to the index.
fn no_walk() -> SolveConfig {
    SolveConfig { whole_sky_without_index: false, ..SolveConfig::default() }
}

const WHOLE_SKY: &str = "position prior cleared";
const EVERY_DETECTION: &str = "every detection";
const RECOVERED_SCALE: &str = "recovered scale";
const SCALE_SWEEP: &str = "bounded scale sweep";

fn said(events: &[Event], what: &str) -> bool {
    events.iter().any(|e| e.message.contains(what))
}

/// The field sizes the sky was still searched at after each empty index.
fn walked(events: &[Event]) -> Vec<u64> {
    events.iter().filter_map(|e| e.spiral_rungs).collect()
}

fn assert_in_place(sol: &SolveSolution) {
    let (ra, dec) = sol.wcs.pixel_to_sky(SIZE as f64 / 2.0, SIZE as f64 / 2.0);
    assert!((ra - RA0).abs() < 1e-3 && (dec - DEC0).abs() < 1e-3, "{ra} {dec}");
    assert!((sol.pixel_scale_arcsec / SCALE - 1.0).abs() < 1e-3, "scale {}", sol.pixel_scale_arcsec);
}

#[test]
fn the_steps_with_an_index() {
    let s = synthetic_sky();
    let cache = Caches::deep_only(&s.cache);
    let run = |frame: &PathBuf, h: SolveHints| {
        events_of(|| solve_with_index(frame, &h, &cache, &[&s.index], &SolveConfig::default(), None))
    };

    // A right header: around the position, nothing else.
    let (events, sol) = run(&s.frame, hints(Some(0.0), Some(1.0)));
    assert_in_place(&sol.unwrap());
    assert!(!said(&events, "hinted solve failed"));

    // A wrong position, also with a scale 3 times off either way: after the round stars and every detection
    // around it the index is asked, and it answers.
    for times in [1.0, 3.0, 1.0 / 3.0] {
        let (events, sol) = run(&s.frame, hints(Some(20.0), Some(times)));
        assert_in_place(&sol.unwrap());
        assert!(said(&events, WHOLE_SKY), "scale times {times}");
        let at = |what: &str| events.iter().position(|e| e.message.contains(what));
        assert!(at(EVERY_DETECTION).is_some_and(|i| Some(i) < at(WHOLE_SKY)), "scale times {times}");
        for step in [RECOVERED_SCALE, SCALE_SWEEP] {
            assert!(!said(&events, step), "scale times {times}: {step}");
        }
        assert_eq!(walked(&events), Vec::<u64>::new(), "scale times {times}");
    }

    // Nothing solves this one. The index serves its field, so no scale is tried and no sky is walked.
    let (events, sol) = run(&s.stranger, hints(Some(20.0), Some(1.0)));
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert!(said(&events, WHOLE_SKY));
    assert!(!said(&events, RECOVERED_SCALE) && !said(&events, SCALE_SWEEP));
    assert_eq!(walked(&events), [0], "the index was asked once, and no field size was left to the sky");

    // A field under the narrowest one the index serves keeps the scale sweep around its position.
    let narrow = 0.5 * s.index.min_fov_deg() / (SCALE * SIZE as f64 / 3600.0);
    let (events, sol) = run(&s.stranger, hints(Some(20.0), Some(narrow)));
    assert!(sol.is_err());
    assert!(said(&events, WHOLE_SKY) && said(&events, SCALE_SWEEP));

    // Without a position: a hinted field under 6 degrees leaves nothing to walk, one of 7 degrees the widest sizes.
    let (events, sol) = run(&s.stranger, hints(None, Some(2.0)));
    assert!(sol.is_err());
    assert_eq!(walked(&events), [0]);
    let (events, sol) = run(&s.stranger, hints(None, Some(4.5)));
    assert!(sol.is_err());
    assert_eq!(walked(&events), [2], "7.0 and 10.5 degrees");
}

#[test]
fn without_an_index_the_sky_is_not_walked_when_told_so() {
    let s = synthetic_sky();
    let cache = Caches::deep_only(&s.cache);
    let run = |frame: &PathBuf, h: SolveHints, cfg: SolveConfig| {
        events_of(|| solve_with_index(frame, &h, &cache, &[], &cfg, None))
    };

    let (_, sol) = run(&s.frame, hints(Some(0.0), Some(1.0)), no_walk());
    assert_in_place(&sol.unwrap());

    // A wrong position: every step around it, then the end.
    let (events, sol) = run(&s.frame, hints(Some(20.0), Some(1.0)), no_walk());
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert!(said(&events, SCALE_SWEEP));
    assert!(!said(&events, WHOLE_SKY));

    // No position: there is nowhere to look.
    let (events, sol) = run(&s.frame, hints(None, Some(1.0)), no_walk());
    let e = sol.unwrap_err();
    assert!(e.is::<SolveFailure>());
    assert!(e.to_string().contains("no quad index"), "{e}");
    assert!(!said(&events, "solve started"), "no search began");

    // The published behaviour is the default: the sky is walked (at a coarse scale here, to keep it short).
    let (events, sol) = run(&s.stranger, hints(Some(20.0), Some(6.0)), SolveConfig::default());
    assert!(sol.is_err());
    assert!(said(&events, WHOLE_SKY) && said(&events, SCALE_SWEEP));
}

#[test]
fn the_sky_is_never_walked_when_told_so() {
    let s = synthetic_sky();
    let cache = Caches::deep_only(&s.cache);
    let never = SolveConfig { walk_whole_sky: false, ..SolveConfig::default() };
    let run = |frame: &PathBuf, h: SolveHints, indexes: &[&QuadIndex], cfg: &SolveConfig| {
        events_of(|| solve_with_index(frame, &h, &cache, indexes, cfg, None))
    };

    // No hints, a picture the index does not know: no field size is left to the sky, where the default keeps the widest.
    let (events, sol) = run(&s.stranger, hints(None, None), &[&s.index], &never);
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert_eq!(walked(&events), [0]);
    let (events, sol) = run(&s.stranger, hints(None, Some(4.5)), &[&s.index], &SolveConfig::default());
    assert!(sol.is_err());
    assert_eq!(walked(&events), [2], "7.0 and 10.5 degrees");

    // The index still answers for the picture it knows, and a position is searched around as ever.
    let (_, sol) = run(&s.frame, hints(None, None), &[&s.index], &never);
    assert_in_place(&sol.unwrap());
    let (_, sol) = run(&s.frame, hints(Some(0.0), Some(1.0)), &[&s.index], &never);
    assert_in_place(&sol.unwrap());

    // A wrong position with a wide scale: every step around it, the index over the whole sky, and no walk.
    let (events, sol) = run(&s.stranger, hints(Some(20.0), Some(4.5)), &[&s.index], &never);
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert!(said(&events, WHOLE_SKY));
    assert_eq!(walked(&events), [0]);

    // Without an index either, though `whole_sky_without_index` is left on.
    let (events, sol) = run(&s.frame, hints(None, Some(1.0)), &[], &never);
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert!(!said(&events, "solve started"), "no search began");
    let (events, sol) = run(&s.frame, hints(Some(20.0), Some(1.0)), &[], &never);
    assert!(sol.unwrap_err().is::<SolveFailure>());
    assert!(said(&events, SCALE_SWEEP) && !said(&events, WHOLE_SKY));
}
