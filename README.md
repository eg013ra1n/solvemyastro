# solvemyastro

An astrometric plate solver: give it an astronomical image, and it finds where on
the sky the image points, at what scale and rotation. The answer is a WCS (pixel
to sky, and back) with SIP distortion terms.

- Reads FITS and XISF, monochrome and colour.
- Solves with hints (position, scale) or blind, with none.
- Works offline, against a star catalog on your disk made from Gaia DR3. The
  catalog is a download; you can also build your own.
- One Rust crate: a library, and the `solvemyastro` command. No external program
  is called.

It prints or returns the solution. It does not write into your image files.

## Install

The command, with Rust 1.96 or newer:

```
cargo install solvemyastro --features cli --locked
```

The library, in `Cargo.toml`:

```toml
[dependencies]
solvemyastro = "0.6"
```

Coming from 0.5: the command line is the same, and `SolveConfig` has one new
field, `walk_whole_sky`. The CD matrix of a solution now holds the linear terms of
the distortion, and the scale and the angle are those of the middle of the frame;
see [CHANGELOG.md](CHANGELOG.md).

## First solve

**1. Get a catalog.** It comes in four parts called tiers. Each tier adds fainter
stars to the ones before it, so start with the first and add more if you need
them:

| Tier | Download | Meant for fields from |
| ---- | -------- | --------------------- |
| `tier_500` | 0.6 GB | 0.6° |
| `tier_2000` | 1.7 GB | 0.3° |
| `tier_5000` | 2.8 GB | 0.2° |
| `tier_8000` | 2.0 GB | 0.15° |

```
mkdir catalog && cd catalog
curl -LO https://artfrom.space/catalogs/tier_500.zip
curl -LO https://artfrom.space/catalogs/tier_500.zip.sha256
sha256sum -c tier_500.zip.sha256      # macOS: shasum -a 256 -c
unzip tier_500.zip                    # gives tier_500/stars.smac
cd ..
```

**2. Get the index**, if you want to solve without knowing where the image points.
It makes blind solves fast. `index_base` (147 MB) serves fields from about 1.3°,
`index_narrow` (236 MB) from about 0.65°:

```
mkdir index && cd index
curl -LO https://artfrom.space/catalogs/index_base.zip
unzip index_base.zip                  # gives base/quads.smaq
cd ..
```

**3. Solve.**

```
solvemyastro solve frame.fits --tiers catalog --index index/base
solvemyastro solve frame.fits --tiers catalog --ra 83.8 --dec -5.4 --scale 1.73
```

The first line is blind, the second has hints. Add `--json` for one line that a
script can read:

```json
{"ra":83.7794,"dec":-5.3275,"scale":1.7301,"rot":269.91,"matched":282,"rms_px":0.270,"inlier_ratio":0.892,"log10_odds":738.0,"reference_stars":316,"hypotheses":1,"gate":"passed"}
```

(shortened; the real line has all digits)

| Key | Meaning |
| ---- | ------- |
| `ra`, `dec` | The WCS reference position (`CRVAL`), degrees: the image centre, give or take the few pixels by which the distortion terms can shift it |
| `scale` | Arcseconds per pixel |
| `rot` | Angle from the image's +Y axis to north, degrees, counter-clockwise with +X right and +Y up (clockwise for a mirrored image). `y` counts the rows in file order |
| `matched` | Stars matched to the catalog |
| `rms_px` | RMS distance of the matched stars from their catalog places, pixels |
| `reference_stars` | Catalog stars the image was compared with |
| `inlier_ratio` | `matched` / `reference_stars` |
| `log10_odds` | How sure the solver is: 9 means 10^9 to 1 that the match is no accident |
| `hypotheses` | Candidate positions checked |
| `gate` | `passed`, or `off` with `--no-gate` |

Without `--json` the command prints the whole solution, the CD matrix and SIP
coefficients included.

## Hints, and what the solver cannot do

**Hints are options, never read from the image's header.** All are optional:

| Option | Meaning |
| ---- | ------- |
| `--ra`, `--dec` | Field centre, degrees. Give both |
| `--radius` | Search radius around it, degrees. Default 10 |
| `--scale` | Arcseconds per pixel |
| `--fov` | Field of view along the longer side, degrees. Instead of `--scale` |
| `--epoch` | Year of the observation, such as `2025.8`, for the stars' proper motion. Default 2024.04 |

What to expect:

- **Position and scale** solve fastest, usually within a second or two, and need no
  index. Tested down to a field of 0.34° (4000 mm on an APS-C sensor).
- **One of them, or none**: use the index. Without it the solver scans the sky,
  which takes from seconds to minutes.
- **A wrong position** is not final. When a search with `--ra` and `--dec` finds
  nothing, the solver retries by itself, first on every detected star. Then, with an
  index, it looks over the whole sky, from a fifth of the scale you gave to five times
  it. Without one it tries other scales and then the whole sky at your scale, which can
  take minutes.
- **A wrong scale without a position** gets no retry. If you do not trust a hint,
  leave it out.
- **Narrow fields**, under about 0.4°, need both position and scale. With one of
  them or none, the test frames of 0.34° all failed.
- **Very wide fields**: a normal 35 mm lens on an APS-C sensor (38°) is about the
  limit. Fisheye and strongly distorted lenses are not supported.

What it refuses, with exit code 1 and the reason on stderr:

- fewer than 4 usable stars;
- a frame of streaks: of at least 100 detections, 90 % or more are too elongated
  or too faint to use. A frame whose stars trail, but all alike, is a different
  matter: it can solve, given `--ra` and `--dec`;
- a best match that could be an accident: a solution counts only from odds of
  10^9 to 1. The bar rises when more than a million candidates were tried;
- a solution that fails the last checks: an RMS above 2.5 times the matching
  tolerance (8″, held between 4 and 20 pixels), fewer than 6 matched stars, a scale
  outside 0.05 to 60 arcsec/px, or a scale more than 8 times off `--scale`. The
  message then starts with `rejected:`, and `--no-gate` prints the solution
  anyway.

## The command

```
solvemyastro solve <image> (--tiers <dir> | --catalog <dir>) [--index <pack>]...
                   [--ra <deg> --dec <deg>] [--radius <deg>] [--fov <deg> | --scale <arcsec/px>]
                   [--epoch <year>] [--json] [--no-gate]
solvemyastro info <dir>
solvemyastro ingest --gaia <dir> --out <bins> [--mag-limit 21] [--jobs 4] [--verify]
solvemyastro build-tiers --bins <bins> --out <tiers> [--epoch 2016]
solvemyastro build-index --tiers <tiers> --out <pack> [--preset base|narrow |
                   [--min-depth 2] [--max-depth 7] [--stars-per-cell 10] [--quads-per-cell 8]]
solvemyastro package [--tiers <tiers>] [--index <name>=<pack>]... --out <publish>
solvemyastro build-cache --bins <bins> --out <cache> [--epoch 2016]
solvemyastro build-bright-cache --from <cache> --out <cache> [--bright-floor 14]
                   [--target-density 100] [--mode hybrid|floor-only|cap-only]
```

- `solve --tiers` takes the folder that holds the `tier_*` folders and uses all it
  finds. `--catalog` takes one folder with a `stars.smac` in it.
- `info` says what a folder is: a star catalog, tiers, index packs, bins or a
  publish folder, with its counts. `cache-info` is its old name.
- `build-cache` makes one catalog of every star in the bins, without tiers.
  `build-bright-cache` makes a smaller one from it. The tiers replaced both for
  everyday use.
- Results go to stdout, progress to stderr. `-q` shows warnings only, `RUST_LOG`
  overrides both, `--log <file>` also writes every event as a JSON line.
- Exit code: 0 on success, 1 on a failure or a refused solve, 2 on bad arguments.

## The library

```rust
use std::path::Path;

use solvemyastro::layout::discover_layers;
use solvemyastro::{solve_with_index, Caches, QuadIndex, SolveConfig, SolveHints, StarCache};

fn main() -> anyhow::Result<()> {
    // Open once and keep: the files are memory-mapped, not read.
    let tiers = discover_layers(Path::new("catalog"))
        .iter()
        .map(|dir| StarCache::open(dir))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let layers: Vec<&StarCache> = tiers.iter().collect();
    let index = QuadIndex::open(Path::new("index/base"))?;

    let solution = solve_with_index(
        Path::new("frame.fits"),
        &SolveHints::default(), // blind; set the fields you know
        &Caches::layered(&layers),
        &[&index],
        &SolveConfig::default(),
        None, // or a flag to cancel with
    )?;

    let wcs = &solution.wcs;
    let (ra, dec) = wcs.pixel_to_sky(wcs.crpix.0, wcs.crpix.1); // the image centre
    println!("centre {ra:.5} {dec:+.5}, {:.3} arcsec/px", solution.pixel_scale_arcsec);
    let (x, y) = wcs.sky_to_pixel(ra + 0.1, dec); // 0-based pixels
    println!("0.1 degrees further in RA: pixel {x:.1}, {y:.1}");
    Ok(())
}
```

The example also needs `anyhow = "1"`.

- Pixels are 0-based. For a FITS header add 1 to `wcs.crpix`, and write every SIP
  coefficient: the constant ones (`A_0_0`, `B_0_0`) are not zero, nor are the
  constant and linear ones of the reverse tables (`AP`, `BP`).
- A search that found nothing returns an error that downcasts to `SolveFailure`,
  with the reason as a `FailureClass`.
- `SolveConfig::walk_whole_sky = false` keeps a blind solve within the time and memory
  of the index search. By default an image the index does not know is still searched for
  over the whole sky at the widest fields, which can take gigabytes.
- The solver applies its odds test itself. The other last checks of the command are
  in the `accept` module, for you to call.
- `register` aligns one frame to another by their stars, without a catalog.
- The library alone has none of the catalog-building dependencies. They sit behind
  the features `catalog` (Gaia files, tiers, packages) and `cli` (the command,
  includes `catalog`).

The API is documented on [docs.rs](https://docs.rs/solvemyastro). How the index
works and when it is used: [QUAD_INDEX.md](QUAD_INDEX.md).

## Building your own catalog

Only needed for a catalog that differs from the published one. The chain runs from
the Gaia files to what the solver reads:

```
solvemyastro ingest --gaia gaia --out bins --verify
solvemyastro build-tiers --bins bins --out tiers
solvemyastro build-index --tiers tiers --out packs/base --preset base
solvemyastro build-index --tiers tiers --out packs/narrow --preset narrow
solvemyastro solve frame.fits --tiers tiers --index packs/base
```

1. **Gaia data.** Download `GaiaSource_*.csv.gz` files of Gaia DR3 from ESA's
   archive (<https://cdn.gea.esac.esa.int/Gaia/gdr3/gaia_source/>) into one folder.
   With the archive's `_MD5SUM.txt` next to them, `--verify` checks the download
   first; without that file, leave `--verify` out. Some of the files are enough for
   part of the sky, see "Complete cells" below.
2. **Bins.** `ingest` keeps the stars brighter than G 21 with a RUWE under 1.4 (or
   none given). It writes one `healpix_NNNNNN.bin` per HEALPix level-6 cell, sorted
   by magnitude, and `coverage.json`, which says what part of the sky the files
   covered. The result does not depend on `--jobs` or on the order of the files.
   The output folder must not hold bins already.
3. **Tiers.** `build-tiers` cuts every cell by brightness into `tier_500`,
   `tier_2000`, `tier_5000` and `tier_8000` (stars per square degree, counted from
   the brightest). A tier is built in `tier_<d>.partial/` and gets its name only
   when it is finished, so a killed run never leaves a tier that looks complete.
4. **Index packs.** `build-index --preset base` and `--preset narrow` build the two
   packs that are published. `narrow` also needs `tier_2000`.
5. **Publishing**, if you want to share the result:

   ```
   solvemyastro package --tiers tiers --index base=packs/base --index narrow=packs/narrow --out publish
   solvemyastro info publish
   ```

   This writes `tier_<d>.zip` and `index_<name>.zip` with `.sha256` files, and
   `manifest.json` and `index_manifest.json` that list them.

Every command does its stage from the start each time. `build-cache` writes its
folder in place: if it fails midway, delete the folder and run it again.

**Complete cells.** Gaia splits its files by sky position, in smaller cells than the
bins. A cell is complete when the files you have cover all of it;
`solvemyastro info bins` prints how many are. `build-tiers` warns about partial
cells, because their tiers are thinner than their name says. A star near the edge of
a cell can still sit in a neighbouring file.

**Credit.** Catalogs built from Gaia data should carry ESA's line: "This work has
made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and
Analysis Consortium (DPAC)". `package` writes no credit of its own: whoever
publishes a catalog adds it.

## Accuracy and speed

The benchmark is 38 real frames, from a telescope at 0.39 arcsec/px to a lens at
6 arcsec/px. With the four tiers, 0.4.2 solves 37 of them, with hints and blind; the
other is a 24 mm lens frame with a field of about 85°, out of scope. No solution is
wrong. The RMS is under 1 pixel on 33 of the 37. Blind, the `solve` command with both
index packs took 0.2 to 3.6 s per frame on 7 threads of a desktop computer. The first
tier alone was enough to solve the 37 blind.

To run it, work in a clone of the
[repository](https://github.com/eg013ra1n/solvemyastro); the crates.io package does
not carry it. The script downloads the frames (1.5 GB) and the four tiers (7 GB):

```
scripts/fetch_bench_data.sh data
cargo run --release --features cli -- build-index --tiers data/catalogs --out data/index/base --preset base
cargo run --release --features cli -- build-index --tiers data/catalogs --out data/index/narrow --preset narrow
SOLVEMYASTRO_BENCH_DIR=data/bench SOLVEMYASTRO_TIER_DIR=data/catalogs SOLVEMYASTRO_INDEX_DIR=data/index/base \
  cargo test --release --test corpus_bench -- --ignored corpus_layered_tiers --nocapture
```

It prints a line per frame, then compares every WCS with a recorded one bit for bit.
On another kind of machine than the record's the last digits differ, and the test ends
in `WCS differs from the baseline`; the lines above that say what solved.

There are synthetic frames too, from 35 mm to 4000 mm, drawn from the catalog with
the true solution in their headers:

```
cargo run --release --example synth_fields -- --tiers data/catalogs --out data/synth
SOLVEMYASTRO_SYNTH_DIR=data/synth SOLVEMYASTRO_TIER_DIR=data/catalogs \
  SOLVEMYASTRO_INDEX_DIR=data/index/base:data/index/narrow SYNTH_MODE=blind \
  cargo test --release --test synth_bench -- --ignored --nocapture
```

`SYNTH_MODE` is `hinted`, `position`, `scale` or `blind`.

## Method

The solver matches groups of four stars by shape, fits a WCS, and weighs it as a
Bayesian decision after D. Lang, D. W. Hogg, K. Mierle, M. Blanton, S. Roweis,
"Astrometry.net: Blind astrometric calibration of arbitrary astronomical images",
The Astronomical Journal 139, 1782–1800 (2010),
[arXiv:0910.2233](https://arxiv.org/abs/0910.2233). A catalog star that the image does
not show costs nothing; a dense field asks for more evidence by itself. The SIP
distortion is fitted last, and left out when the matched stars cannot support it (they
fill only one row or one column of a 3x3 grid over the frame, for one).

Images are read, and stars detected, by
[rustafits](https://crates.io/crates/rustafits) (3.0 or a later 3.x).

solvemyastro is the plate solver of
[Athenaeum](https://github.com/eg013ra1n/athenaeum), a file and catalog manager for
astrophotographers, and is developed and released on its own.

## License

Apache-2.0. See [LICENSE](LICENSE).
