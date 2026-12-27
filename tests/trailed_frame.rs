//! Frames whose stars trail alike: the trail is common to them and moves none against the others, so the frame solves
//! around its position; a frame of nothing but streaks is refused before any search. Synthetic frame and catalog.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use solvemyastro::cache::build_cache;
use solvemyastro::{solve, Caches, SolveConfig, SolveHints, SolveSolution, StarCache, StarRecord};

const SIZE: usize = 1600;
const SCALE: f64 = 2.0;
const RA0: f64 = 150.0;
const DEC0: f64 = 20.0;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

/// The sky position of a pixel: the gnomonic plane around the frame's centre, north up, east left.
fn sky(x: f64, y: f64) -> (f64, f64) {
    let half = SIZE as f64 / 2.0;
    let xi = (-(x - half) * SCALE / 3600.0).to_radians();
    let eta = ((half - y) * SCALE / 3600.0).to_radians();
    let (sd, cd) = DEC0.to_radians().sin_cos();
    let d = cd - eta * sd;
    let ra = RA0 + xi.atan2(d).to_degrees();
    let dec = (sd + eta * cd).atan2((xi * xi + d * d).sqrt()).to_degrees();
    (ra, dec)
}

/// Adds a Gaussian spot of the given widths and peak.
fn spot(img: &mut [f64], x: f64, y: f64, sx: f64, sy: f64, peak: f64) {
    let r = (5.0 * sx.max(sy)).ceil() as i64;
    for j in (y as i64 - r).max(0)..(y as i64 + r).min(SIZE as i64) {
        for i in (x as i64 - r).max(0)..(x as i64 + r).min(SIZE as i64) {
            let (dx, dy) = ((i as f64 - x) / sx, (j as f64 - y) / sy);
            img[j as usize * SIZE + i as usize] += peak * (-0.5 * (dx * dx + dy * dy)).exp();
        }
    }
}

/// A 16-bit FITS frame of `img` on a noisy sky.
fn write_fits(path: &Path, img: &[f64], rng: &mut Rng) {
    let mut head = String::new();
    for (k, v) in [
        ("SIMPLE", "T"), ("BITPIX", "16"), ("NAXIS", "2"), ("NAXIS1", "1600"), ("NAXIS2", "1600"),
        ("BZERO", "32768"), ("BSCALE", "1"),
    ] {
        head.push_str(&format!("{:<80}", format!("{k:<8}= {v:>20}")));
    }
    head.push_str(&format!("{:<80}", "END"));
    let mut out = head.into_bytes();
    out.resize(out.len().next_multiple_of(2880), b' ');
    for v in img {
        let n = (1000.0 + v + 12.0 * rng.gauss()).clamp(0.0, 65535.0) as i32 - 32768;
        out.extend((n as i16).to_be_bytes());
    }
    out.resize(out.len().next_multiple_of(2880), 0);
    std::fs::File::create(path).unwrap().write_all(&out).unwrap();
}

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
        let (ra, dec) = sky(x, y);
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
    assert!(sol.matched_stars >= 100, "matched {}", sol.matched_stars);
}

#[test]
fn a_frame_of_nothing_but_streaks_is_refused_before_any_search() {
    let e = solve_trailed(0).expect_err("nothing in the frame is shaped like a star").to_string();
    assert!(e.contains("stars are trailed") || e.contains("too few stars after selection"), "{e}");
}

/// Counts the solver's "retrying" events.
struct Retries(Arc<AtomicUsize>);

impl tracing::field::Visit for Retries {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" && format!("{value:?}").contains("hinted solve failed") {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl tracing::Subscriber for Retries {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        event.record(&mut Retries(self.0.clone()));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn retries_of(solve: impl FnOnce() -> anyhow::Result<SolveSolution>) -> (usize, anyhow::Result<SolveSolution>) {
    let n = Arc::new(AtomicUsize::new(0));
    let result = tracing::subscriber::with_default(Retries(n.clone()), solve);
    (n.load(Ordering::Relaxed), result)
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
