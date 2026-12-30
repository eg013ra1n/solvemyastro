//! Frames whose stars trail alike: the trail is common to them and moves none against the others, so the frame solves
//! around its position; a frame of nothing but streaks is refused before any search. Synthetic frame and catalog.

mod common;

use common::frame::{events_of, sky, spot, write_fits, Rng, DEC0, RA0, SIZE};
use solvemyastro::cache::build_cache;
use solvemyastro::{solve, Caches, SolveConfig, SolveHints, SolveSolution, StarCache, StarRecord};

const SCALE: f64 = 2.0;

/// Solves a frame of 160 stars trailed alike (1.6 x 4.8 px) and `round` round spots that are in no catalog.
fn solve_trailed(round: usize) -> anyhow::Result<SolveSolution> {
    let tmp = tempfile::tempdir().unwrap();
    let mut rng = Rng(88);
    let mut img = vec![0.0; SIZE * SIZE];
    let mut stars = Vec::new();
    // The catalog reaches past the frame on every side.
    for k in 0..640 {
        let span = 2.0 * SIZE as f64;
        let (x, y) = (rng.unit() * span - SIZE as f64 / 2.0, rng.unit() * span - SIZE as f64 / 2.0);
        let mag = 7.0 + 4.0 * k as f64 / 640.0;
        spot(&mut img, x, y, 4.8, 1.6, 20000.0 * 10f64.powf(-0.4 * (mag - 7.0)));
        let (ra, dec) = sky(x, y, SCALE);
        stars.push(StarRecord { ra, dec, mag: mag as f32, pmra_mas_yr: 0.0, pmdec_mas_yr: 0.0 });
    }
    for _ in 0..round {
        let (x, y) = (rng.unit() * SIZE as f64, rng.unit() * SIZE as f64);
        spot(&mut img, x, y, 1.6, 1.6, 20000.0);
    }
    let frame = tmp.path().join("trailed.fits");
    write_fits(&frame, &img, &mut rng);
    let catalog = tmp.path().join("catalog");
    build_cache(stars, &catalog, 2016.0, |_| {}).unwrap();
    let cache = StarCache::open(&catalog).unwrap();
    let hints = SolveHints {
        ra: Some(RA0),
        dec: Some(DEC0),
        pixel_scale_arcsec: Some(SCALE),
        search_radius_deg: Some(1.0),
        ..Default::default()
    };
    solve(&frame, &hints, &Caches::deep_only(&cache), &SolveConfig::default(), None)
}

#[test]
fn a_frame_of_evenly_trailed_stars_solves_around_its_position() {
    let sol = solve_trailed(40).expect("the trailed stars match the catalog");
    assert!((sol.pixel_scale_arcsec / SCALE - 1.0).abs() < 1e-3, "scale {}", sol.pixel_scale_arcsec);
    assert_eq!(sol.rms_residual_arcsec, sol.rms_residual_px * sol.pixel_scale_arcsec);
    assert!(sol.matched_stars >= 100, "matched {}", sol.matched_stars);
}

#[test]
fn a_frame_of_nothing_but_streaks_is_refused_before_any_search() {
    let e = solve_trailed(0).expect_err("nothing in the frame is shaped like a star").to_string();
    assert!(e.contains("stars are trailed") || e.contains("too few stars after selection"), "{e}");
}

fn retries_of(solve: impl FnOnce() -> anyhow::Result<SolveSolution>) -> (usize, anyhow::Result<SolveSolution>) {
    let (events, result) = events_of(solve);
    (events.iter().filter(|e| e.message.contains("hinted solve failed")).count(), result)
}

#[test]
fn a_refusal_no_hint_can_change_is_the_answer() {
    // The same counter sees the retry of a frame that has one.
    let (retries, solved) = retries_of(|| solve_trailed(40));
    assert!(solved.is_ok());
    assert_eq!(retries, 1);
    // Streaks: refused at once, no other hint is tried.
    let (retries, refused) = retries_of(|| solve_trailed(0));
    assert!(refused.is_err());
    assert_eq!(retries, 0);
}

#[test]
fn an_unreadable_file_is_read_once() {
    let tmp = tempfile::tempdir().unwrap();
    let catalog = tmp.path().join("catalog");
    let star = StarRecord { ra: RA0, dec: DEC0, mag: 8.0, pmra_mas_yr: 0.0, pmdec_mas_yr: 0.0 };
    build_cache(vec![star], &catalog, 2016.0, |_| {}).unwrap();
    let cache = StarCache::open(&catalog).unwrap();
    let frame = tmp.path().join("broken.fits");
    std::fs::write(&frame, b"not a FITS file").unwrap();
    let hints = SolveHints {
        ra: Some(RA0),
        dec: Some(DEC0),
        pixel_scale_arcsec: Some(SCALE),
        ..Default::default()
    };
    let (retries, refused) = retries_of(|| {
        solve(&frame, &hints, &Caches::deep_only(&cache), &SolveConfig::default(), None)
    });
    assert!(refused.is_err());
    assert_eq!(retries, 0);
}
