//! The WCS type: a gnomonic (TAN) projection with a CD matrix, and optional SIP
//! distortion.
//!
//! Pixels are 0-based, with `(0, 0)` at the centre of the first pixel of the
//! file; `y` counts the rows in file order. FITS headers count from 1, so
//! `CRPIX1 = crpix.0 + 1` and `CRPIX2 = crpix.1 + 1`.
//!
//! ```
//! use solvemyastro::WcsSolution;
//!
//! let step = 1.5 / 3600.0; // 1.5 arcsec per pixel
//! let wcs = WcsSolution {
//!     crpix: (2000.0, 1500.0),
//!     crval: (180.0, 40.0),
//!     cd: [[-step, 0.0], [0.0, step]], // east to the left, north up
//!     sip_forward: None,
//!     sip_reverse: None,
//! };
//! let (ra, dec) = wcs.pixel_to_sky(2000.0, 1500.0);
//! assert!((ra - 180.0).abs() < 1e-9 && (dec - 40.0).abs() < 1e-9);
//! assert!((wcs.pixel_scale_arcsec() - 1.5).abs() < 1e-6);
//! ```
//!
//! # References
//!
//! - E. W. Greisen, M. R. Calabretta, "Representations of world coordinates in
//!   FITS", A&A 395, 1061-1075 (2002): the CD matrix.
//! - M. R. Calabretta, E. W. Greisen, "Representations of celestial coordinates in
//!   FITS", A&A 395, 1077-1122 (2002): the TAN projection; the rotation of a CD
//!   matrix as the mean of its two axes' angles (eqs. 191 and 192).
//! - D. L. Shupe, M. Moshir, J. Li, D. Makovoz, R. Narron, R. N. Hook, "The SIP
//!   Convention for Representing Distortion in FITS Image Headers", ADASS XIV,
//!   ASP Conf. Ser. 347, 491 (2005): the distortion polynomials; `A` and `B` hold
//!   the quadratic and higher terms, the linear ones belong to the CD matrix.

/// SIP forward/reverse distortion polynomial. `coeffs[i][j]` is the
/// coefficient of `u^i v^j`. The solver's forward tables have a constant term
/// (their linear terms are in the CD matrix), its reverse tables a constant and
/// linear ones, so write every term to a header. Empty ⇒ no distortion.
#[derive(Clone, Debug, Default)]
pub struct SipCoefficients {
    /// Highest total power of the polynomial.
    pub order: u8,
    /// Triangular coefficient table indexed `[i][j]`, i+j ≤ order.
    pub coeffs: Vec<Vec<f64>>,
}

impl SipCoefficients {
    /// Distortion offset at the pixel offset `(u, v)` from the reference pixel.
    pub fn evaluate(&self, u: f64, v: f64) -> f64 {
        let mut acc = 0.0;
        for (i, row) in self.coeffs.iter().enumerate() {
            for (j, &c) in row.iter().enumerate() {
                if c != 0.0 {
                    acc += c * u.powi(i as i32) * v.powi(j as i32);
                }
            }
        }
        acc
    }

    /// The coefficient of `u^i v^j`, 0 when the table does not hold it.
    fn at(&self, i: usize, j: usize) -> f64 {
        self.coeffs.get(i).and_then(|row| row.get(j)).copied().unwrap_or(0.0)
    }

    /// The polynomial `c·self + d·other`, term by term.
    fn mixed(&self, c: f64, other: &Self, d: f64) -> Self {
        let order = self.order.max(other.order);
        let n = order as usize + 1;
        let coeffs = (0..n)
            .map(|i| (0..n).map(|j| c * self.at(i, j) + d * other.at(i, j)).collect())
            .collect();
        Self { order, coeffs }
    }

    /// The polynomial in `(x, y)` that `self` is after `(u, v) = m·(x, y)`: exact,
    /// a linear substitution keeps the order.
    fn substituted(&self, m: [[f64; 2]; 2]) -> Self {
        let n = self.order as usize + 1;
        let times = |p: Vec<Vec<f64>>, [mx, my]: [f64; 2]| {
            let mut out = vec![vec![0.0; n]; n];
            for (i, row) in p.iter().enumerate() {
                for (j, &c) in row.iter().enumerate().filter(|(_, &c)| c != 0.0) {
                    out[i + 1][j] += c * mx;
                    out[i][j + 1] += c * my;
                }
            }
            out
        };
        let mut coeffs = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in (0..n - i).filter(|&j| self.at(i, j) != 0.0) {
                let mut term = vec![vec![0.0; n]; n];
                term[0][0] = self.at(i, j);
                for _ in 0..i {
                    term = times(term, m[0]);
                }
                for _ in 0..j {
                    term = times(term, m[1]);
                }
                for (sum, row) in coeffs.iter_mut().zip(&term) {
                    for (s, t) in sum.iter_mut().zip(row) {
                        *s += t;
                    }
                }
            }
        }
        Self { order: self.order, coeffs }
    }
}

/// Gnomonic (TAN) projection helpers. (ra,dec,ra0,dec0) in degrees;
/// tangent-plane (xi,eta) in degrees.
pub(crate) mod tan {
    pub fn sky_to_tangent(ra: f64, dec: f64, ra0: f64, dec0: f64) -> (f64, f64) {
        let (rar, decr) = (ra.to_radians(), dec.to_radians());
        let (ra0r, dec0r) = (ra0.to_radians(), dec0.to_radians());
        let d = rar - ra0r;
        let cos_c = dec0r.sin() * decr.sin() + dec0r.cos() * decr.cos() * d.cos();
        let xi = decr.cos() * d.sin() / cos_c;
        let eta =
            (dec0r.cos() * decr.sin() - dec0r.sin() * decr.cos() * d.cos()) / cos_c;
        (xi.to_degrees(), eta.to_degrees())
    }

    pub fn tangent_to_sky(xi_deg: f64, eta_deg: f64, ra0: f64, dec0: f64) -> (f64, f64) {
        let (xi, eta) = (xi_deg.to_radians(), eta_deg.to_radians());
        let (ra0r, dec0r) = (ra0.to_radians(), dec0.to_radians());
        let rho = (xi * xi + eta * eta).sqrt();
        if rho < 1e-15 {
            return (ra0, dec0);
        }
        let c = rho.atan();
        let dec = (c.cos() * dec0r.sin() + eta * c.sin() * dec0r.cos() / rho).asin();
        let ra = ra0r
            + (xi * c.sin())
                .atan2(rho * dec0r.cos() * c.cos() - eta * dec0r.sin() * c.sin());
        (ra.to_degrees().rem_euclid(360.0), dec.to_degrees())
    }
}

/// A complete WCS: linear CD + gnomonic, plus optional SIP distortion.
#[derive(Clone, Debug)]
pub struct WcsSolution {
    /// Reference pixel (0-based), typically image centre.
    pub crpix: (f64, f64),
    /// The projection's tangent point (RA, Dec), degrees: the sky at the
    /// reference pixel when there is no SIP distortion.
    pub crval: (f64, f64),
    /// CD matrix (deg/px): `cd[0]=CD1_*`, `cd[1]=CD2_*`.
    pub cd: [[f64; 2]; 2],
    /// SIP forward (A, B) applied to pixel offsets before CD.
    pub sip_forward: Option<(SipCoefficients, SipCoefficients)>,
    /// SIP reverse (AP, BP) for sky→pixel.
    pub sip_reverse: Option<(SipCoefficients, SipCoefficients)>,
}

impl WcsSolution {
    /// Sky position (RA, Dec), degrees, of the pixel `(x, y)`, 0-based.
    pub fn pixel_to_sky(&self, x: f64, y: f64) -> (f64, f64) {
        let (mut u, mut v) = (x - self.crpix.0, y - self.crpix.1);
        if let Some((a, b)) = &self.sip_forward {
            let (du, dv) = (a.evaluate(u, v), b.evaluate(u, v));
            u += du;
            v += dv;
        }
        let xi = self.cd[0][0] * u + self.cd[0][1] * v;
        let eta = self.cd[1][0] * u + self.cd[1][1] * v;
        tan::tangent_to_sky(xi, eta, self.crval.0, self.crval.1)
    }

    /// Pixel `(x, y)`, 0-based, of a sky position in degrees. Meant for
    /// positions near the frame: a gnomonic projection has no answer 90 degrees
    /// and more from its centre.
    pub fn sky_to_pixel(&self, ra: f64, dec: f64) -> (f64, f64) {
        let (xi, eta) = tan::sky_to_tangent(ra, dec, self.crval.0, self.crval.1);
        let det = self.cd[0][0] * self.cd[1][1] - self.cd[0][1] * self.cd[1][0];
        if det.abs() < 1e-30 {
            return (f64::NAN, f64::NAN);
        }
        let inv = 1.0 / det;
        let mut u = inv * (self.cd[1][1] * xi - self.cd[0][1] * eta);
        let mut v = inv * (-self.cd[1][0] * xi + self.cd[0][0] * eta);
        if let Some((ap, bp)) = &self.sip_reverse {
            let (du, dv) = (ap.evaluate(u, v), bp.evaluate(u, v));
            u += du;
            v += dv;
        }
        (u + self.crpix.0, v + self.crpix.1)
    }

    /// `I + the linear terms of the forward distortion`: what the CD matrix is
    /// multiplied by to be the whole map's derivative at the reference pixel.
    fn linear_distortion(&self) -> [[f64; 2]; 2] {
        match &self.sip_forward {
            Some((a, b)) => [[1.0 + a.at(1, 0), a.at(0, 1)], [b.at(1, 0), 1.0 + b.at(0, 1)]],
            None => [[1.0, 0.0], [0.0, 1.0]],
        }
    }

    /// Derivative of the map from pixels to the tangent plane at the reference
    /// pixel, deg/px: the CD matrix with the distortion's linear terms.
    fn derivative_at_crpix(&self) -> [[f64; 2]; 2] {
        let (cd, l) = (self.cd, self.linear_distortion());
        let at = |i: usize, j: usize| cd[i][0] * l[0][j] + cd[i][1] * l[1][j];
        [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]]
    }

    /// The same map with the linear terms of the forward distortion in the CD
    /// matrix, where the SIP convention has them, so that a reader of the CD
    /// matrix alone gets the scale and the rotation right. The reference pixel, the
    /// tangent point and the constant terms stay.
    pub(crate) fn with_linear_terms_in_cd(self) -> Self {
        let l = self.linear_distortion();
        let det = l[0][0] * l[1][1] - l[0][1] * l[1][0];
        let Some((a, b)) = self.sip_forward.as_ref().filter(|_| det.is_finite() && det.abs() > 1e-12) else {
            return self;
        };
        // CD·(L·x + h(x)) = (CD·L)·(x + L⁻¹·h(x)), with h the other terms.
        let mut fa = a.mixed(l[1][1] / det, b, -l[0][1] / det);
        let mut fb = a.mixed(-l[1][0] / det, b, l[0][0] / det);
        for p in [&mut fa, &mut fb] {
            if p.order >= 1 {
                p.coeffs[1][0] = 0.0;
                p.coeffs[0][1] = 0.0;
            }
        }
        // The undistorted offset is now U' = L⁻¹·U, so U + AP(U) = U' + (L - I)·U' + AP(L·U').
        let sip_reverse = self.sip_reverse.as_ref().map(|(ap, bp)| {
            let (mut ra, mut rb) = (ap.substituted(l), bp.substituted(l));
            for (p, row, own) in [(&mut ra, l[0], 0), (&mut rb, l[1], 1)] {
                if p.order >= 1 {
                    p.coeffs[1][0] += row[0] - f64::from(own == 0);
                    p.coeffs[0][1] += row[1] - f64::from(own == 1);
                }
            }
            (ra, rb)
        });
        Self { cd: self.derivative_at_crpix(), sip_forward: Some((fa, fb)), sip_reverse, ..self }
    }

    /// Pixel scale (arcsec/px) at the reference pixel, geometric mean of the two
    /// axes. The distortion's linear terms count; its higher ones are zero there.
    pub fn pixel_scale_arcsec(&self) -> f64 {
        let d = self.derivative_at_crpix();
        (d[0][0].hypot(d[1][0]) * d[0][1].hypot(d[1][1])).sqrt() * 3600.0
    }

    /// Field rotation, degrees in `[0, 360)`: the angle from the image's +Y axis
    /// to north, counter-clockwise with +X to the right and +Y up. For a mirrored
    /// frame (CD matrix with a positive determinant) it counts clockwise.
    ///
    /// It is the rotation of the whole map from pixels to the tangent plane, by its
    /// derivative at the reference pixel (the frame's middle in the solver's
    /// solutions), and the mean of what the X and the Y axis say: with skew the two
    /// differ and neither is preferred (Calabretta & Greisen 2002, eqs. 191, 192).
    /// North is the one at the sky the reference pixel looks at: the distortion's
    /// constant terms put it beside the tangent point, and near a pole the meridians
    /// of the two places are turned by the difference of their RA times sin(Dec).
    pub fn field_rotation_deg(&self) -> f64 {
        let d = self.derivative_at_crpix();
        let hand = (d[0][0] * d[1][1] - d[0][1] * d[1][0]).signum();
        let x = (hand * d[1][0]).atan2(hand * d[0][0]).to_degrees();
        let y = (-d[0][1]).atan2(d[1][1]).to_degrees();
        // The mean on the circle: half the short way from Y to X.
        let apart = (x - y + 540.0).rem_euclid(360.0) - 180.0;
        let (ra, dec) = self.pixel_to_sky(self.crpix.0, self.crpix.1);
        let d_ra = (ra - self.crval.0 + 540.0).rem_euclid(360.0) - 180.0;
        (y + apart / 2.0 - d_ra * dec.to_radians().sin()).rem_euclid(360.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_wcs_round_trips() {
        // 1.5"/px, no rotation, centre at (180, 40), 0-based crpix.
        let s = 1.5 / 3600.0;
        let w = WcsSolution {
            crpix: (2000.0, 1500.0),
            crval: (180.0, 40.0),
            cd: [[s, 0.0], [0.0, s]],
            sip_forward: None,
            sip_reverse: None,
        };
        let (ra, dec) = w.pixel_to_sky(2000.0, 1500.0);
        assert!((ra - 180.0).abs() < 1e-9 && (dec - 40.0).abs() < 1e-9);
        let (x, y) = w.sky_to_pixel(ra, dec);
        assert!((x - 2000.0).abs() < 1e-6 && (y - 1500.0).abs() < 1e-6);
        let (rx, ry) = w.sky_to_pixel(w.pixel_to_sky(2123.0, 1402.0).0, w.pixel_to_sky(2123.0, 1402.0).1);
        assert!((rx - 2123.0).abs() < 1e-4 && (ry - 1402.0).abs() < 1e-4);
        assert!((w.pixel_scale_arcsec() - 1.5).abs() < 1e-6);
    }

    /// A TAN matrix of `scale` arcsec/px: north `rot` degrees from +Y, +X leaning by `skew`.
    fn cd(scale: f64, rot: f64, skew: f64, mirrored: bool) -> [[f64; 2]; 2] {
        let s = scale / 3600.0;
        let (xs, xc) = (rot + skew).to_radians().sin_cos();
        let (ys, yc) = rot.to_radians().sin_cos();
        let hand = if mirrored { 1.0 } else { -1.0 };
        [[hand * s * xc, -s * ys], [hand * s * xs, s * yc]]
    }

    fn poly(terms: &[(usize, usize, f64)]) -> SipCoefficients {
        let mut coeffs = vec![vec![0.0; 4]; 4];
        for &(i, j, c) in terms {
            coeffs[i][j] = c;
        }
        SipCoefficients { order: 3, coeffs }
    }

    /// A solution as the solver fits it: a matrix off by a turn, a skew and a scale,
    /// which the linear terms of the distortion put right.
    fn repaired(rot: f64) -> WcsSolution {
        WcsSolution {
            crpix: (3124.0, 2088.0),
            crval: (311.958, 31.496),
            cd: cd(1.884, rot, 0.3, false),
            sip_forward: Some((
                poly(&[(0, 0, 2.03), (1, 0, 0.0004), (0, 1, -0.0055), (2, 0, 3.0e-8), (1, 1, -2.0e-8), (3, 0, -3.8e-10), (1, 2, -3.7e-10)]),
                poly(&[(0, 0, 0.35), (1, 0, 0.0011), (0, 1, 0.0021), (0, 2, 5.0e-8), (2, 1, -3.8e-10), (0, 3, -4.1e-10)]),
            )),
            sip_reverse: Some((
                poly(&[(0, 0, -2.0), (1, 0, -0.0004), (0, 1, 0.0055), (2, 0, -3.0e-8), (3, 0, 3.8e-10), (1, 2, 3.7e-10)]),
                poly(&[(0, 0, -0.35), (1, 0, -0.0011), (0, 1, -0.0021), (1, 1, 1.0e-8), (2, 1, 3.8e-10), (0, 3, 4.1e-10)]),
            )),
        }
    }

    #[test]
    fn rotation_is_the_mean_of_both_axes() {
        for mirrored in [false, true] {
            for rot in [0.0, 95.8, 179.95, 275.9, 359.9] {
                for skew in [0.0, 0.4, -0.4] {
                    let w = WcsSolution {
                        crpix: (0.0, 0.0),
                        crval: (10.0, 20.0),
                        cd: cd(1.5, rot, skew, mirrored),
                        sip_forward: None,
                        sip_reverse: None,
                    };
                    let off = (w.field_rotation_deg() - rot - skew / 2.0 + 540.0).rem_euclid(360.0) - 180.0;
                    assert!(off.abs() < 1e-9, "{mirrored} {rot} {skew}: {}", w.field_rotation_deg());
                }
            }
        }
    }

    /// The angle and the scale against the map itself: small steps along both pixel
    /// axes about the reference pixel, read on the plane that touches the sky where the
    /// reference pixel looks, two pixels from the tangent point: near a pole north is
    /// another one there.
    #[test]
    fn rotation_and_scale_are_those_of_the_whole_map() {
        for (rot, dec, hand) in [
            (0.2, 31.496, -1.0),
            (95.8, 31.496, -1.0),
            (275.6, 31.496, -1.0),
            (275.6, 89.9, -1.0),
            (95.8, 89.9, 1.0),
            (275.6, -89.9, -1.0),
        ] {
            let mut w = repaired(rot);
            w.crval.1 = dec;
            // A mirrored frame: the X axis of the matrix turned round.
            w.cd = w.cd.map(|row| [-hand * row[0], row[1]]);
            let (ra0, dec0) = w.pixel_to_sky(w.crpix.0, w.crpix.1);
            let on_plane = |u: f64, v: f64| {
                let (ra, dec) = w.pixel_to_sky(w.crpix.0 + u, w.crpix.1 + v);
                tan::sky_to_tangent(ra, dec, ra0, dec0)
            };
            let step = |a: (f64, f64), b: (f64, f64)| ((a.0 - b.0) / 40.0, (a.1 - b.1) / 40.0);
            let x = step(on_plane(20.0, 0.0), on_plane(-20.0, 0.0));
            let y = step(on_plane(0.0, 20.0), on_plane(0.0, -20.0));
            let (rx, ry) = ((hand * x.1).atan2(hand * x.0).to_degrees(), (-y.0).atan2(y.1).to_degrees());
            let want = ry + ((rx - ry + 540.0).rem_euclid(360.0) - 180.0) / 2.0;
            let off = (w.field_rotation_deg() - want + 540.0).rem_euclid(360.0) - 180.0;
            assert!(off.abs() < 1e-4, "{rot} at {dec}: {} against {want}", w.field_rotation_deg());
            let scale = (x.0.hypot(x.1) * y.0.hypot(y.1)).sqrt() * 3600.0;
            assert!((w.pixel_scale_arcsec() / scale - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn folding_moves_the_linear_terms_and_nothing_else() {
        let w = repaired(275.6);
        let f = w.clone().with_linear_terms_in_cd();
        let (a, b) = f.sip_forward.as_ref().unwrap();
        assert_eq!([a.at(1, 0), a.at(0, 1), b.at(1, 0), b.at(0, 1)], [0.0; 4]);
        assert_eq!((f.crpix, f.crval), (w.crpix, w.crval));
        assert!((f.field_rotation_deg() - w.field_rotation_deg()).abs() < 1e-9);
        assert!((f.pixel_scale_arcsec() - w.pixel_scale_arcsec()).abs() < 1e-9);
        // The matrix alone now has them too.
        let bare = WcsSolution { sip_forward: None, sip_reverse: None, ..f.clone() };
        for (m, n) in bare.cd.iter().flatten().zip(w.derivative_at_crpix().iter().flatten()) {
            assert!((m - n).abs() < 1e-15, "{m} {n}");
        }
        for x in [0.0, 1500.0, 3124.0, 6247.0] {
            for y in [0.0, 900.0, 2088.0, 4175.0] {
                let (s, t) = (w.pixel_to_sky(x, y), f.pixel_to_sky(x, y));
                assert!((s.0 - t.0).abs() < 1e-11 && (s.1 - t.1).abs() < 1e-11, "{x} {y}: {s:?} {t:?}");
                let (p, q) = (w.sky_to_pixel(s.0, s.1), f.sky_to_pixel(s.0, s.1));
                assert!((p.0 - q.0).abs() < 1e-7 && (p.1 - q.1).abs() < 1e-7, "{x} {y}: {p:?} {q:?}");
            }
        }
        // Nothing to fold: the solution comes back as it was.
        assert_eq!(bare.clone().with_linear_terms_in_cd().cd, bare.cd);
    }
}
