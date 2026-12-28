//! A synthetic frame and the sky it shows, and the solver's log events while it is solved.

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const SIZE: usize = 1600;
pub const RA0: f64 = 150.0;
pub const DEC0: f64 = 20.0;

pub struct Rng(pub u64);

impl Rng {
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn gauss(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

/// The sky position of a pixel at `scale` arcsec/px: the gnomonic plane around the frame's centre, north up, east left.
pub fn sky(x: f64, y: f64, scale: f64) -> (f64, f64) {
    let half = SIZE as f64 / 2.0;
    let xi = (-(x - half) * scale / 3600.0).to_radians();
    let eta = ((half - y) * scale / 3600.0).to_radians();
    let (sd, cd) = DEC0.to_radians().sin_cos();
    let d = cd - eta * sd;
    let ra = RA0 + xi.atan2(d).to_degrees();
    let dec = (sd + eta * cd).atan2((xi * xi + d * d).sqrt()).to_degrees();
    (ra, dec)
}

/// Adds a Gaussian spot of the given widths and peak.
pub fn spot(img: &mut [f64], x: f64, y: f64, sx: f64, sy: f64, peak: f64) {
    let r = (5.0 * sx.max(sy)).ceil() as i64;
    for j in (y as i64 - r).max(0)..(y as i64 + r).min(SIZE as i64) {
        for i in (x as i64 - r).max(0)..(x as i64 + r).min(SIZE as i64) {
            let (dx, dy) = ((i as f64 - x) / sx, (j as f64 - y) / sy);
            img[j as usize * SIZE + i as usize] += peak * (-0.5 * (dx * dx + dy * dy)).exp();
        }
    }
}

/// A 16-bit FITS frame of `img` on a noisy sky.
pub fn write_fits(path: &Path, img: &[f64], rng: &mut Rng) {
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

/// One log event of the solver: its message, and `spiral_rungs` where it carries one.
#[derive(Default, Clone, Debug)]
pub struct Event {
    pub message: String,
    pub spiral_rungs: Option<u64>,
}

impl tracing::field::Visit for Event {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }
    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        if field.name() == "spiral_rungs" {
            self.spiral_rungs = Some(value);
        }
    }
}

struct Recorder(Arc<Mutex<Vec<Event>>>);

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut e = Event::default();
        event.record(&mut e);
        self.0.lock().unwrap().push(e);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Runs `solve` and returns the events it logged on this thread, with its result.
pub fn events_of<T>(solve: impl FnOnce() -> T) -> (Vec<Event>, T) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let result = tracing::subscriber::with_default(Recorder(events.clone()), solve);
    let events = events.lock().unwrap().clone();
    (events, result)
}
