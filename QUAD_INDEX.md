# Quad index: building and using it

The quad index makes blind and scale-free solves fast. Without it the solver
searches the sky with a spiral of catalog cones, and the cost grows with the
sky area and the scale range it has to cover: seconds to minutes blind. With
it, an image quad is looked up directly in a precomputed table of catalog
quads. One match gives a full WCS hypothesis, and the search costs the same
anywhere on the sky.

The two published packs can be downloaded ready-made; the
[README](README.md#first-solve) says how. This page is for those who build packs,
ship them with a program, or want to know when a solve uses them.

A frame with both hints, position **and** scale, is searched around the hint
without the index, which is near-instant when the hint is good. When that fails,
the index is asked, over the whole sky.

## Packs

An index is built as one or more **packs**. Each pack is a directory holding
a single file, `quads.smaq`. A solve can use several packs at once.

| Pack | Depths | Fields served | Quads | File | Build time | Peak RAM |
|------|--------|---------------|-------|------|------------|----------|
| base | 2–7 | from ~1.3° | 8.4 M | 147 MB | 24 s | 1.5 GB |
| narrow | 8 (4 quads/cell) | from ~0.65° | 12.6 M | 236 MB | 37 s | 4.9 GB |

"Fields served" is `QuadIndex::min_fov_deg`, four times the shortest quad side in
the pack. Somewhat narrower fields often solve too. Build times and memory were
measured on a desktop computer, on 7 threads.

- **Base** covers the common case: 35 mm lenses to ~1000 mm on APS-C.
- **Narrow** extends blind solving to ~2000 mm on APS-C. It is optional:
  frames this narrow usually come with mount coordinates and a known scale, and
  those solve without an index.

Frames narrower than ~0.5° (3000–4000 mm on APS-C) are not covered by either
pack. Give them both hints; with one or none, some solve and most of the
narrowest fail (see [What to expect](#what-to-expect)).

## Building

### Input

The density-tier catalog: a directory containing `tier_500/` and
`tier_2000/`, each holding a `stars.smac`, as the published tiers unpack and as
`solvemyastro build-tiers` writes them.

- `tier_500` is enough for the base pack.
- The narrow pack also needs `tier_2000`.
- Deeper tiers are not read.

### Commands

`--preset` rebuilds the published packs. It fixes both the tiers and the
parameters:

```
solvemyastro build-index --tiers <catalog dir> --out <index dir>/base --preset base
solvemyastro build-index --tiers <catalog dir> --out <index dir>/narrow --preset narrow
```

`base` is `tier_500` alone at the defaults below (depth 2-7, 10 stars and 8 quads
per cell); `narrow` is `tier_500` + `tier_2000` at depth 8, 10 stars and 4 quads
per cell. A preset names a tier the folder lacks and stops; it cannot be mixed
with the four parameter flags. Without `--preset` the command builds from
those of `tier_500` and `tier_2000` that are there, at the flags given:

```
solvemyastro build-index --tiers <catalog dir> --out <index dir>/mine --min-depth 5 --max-depth 8
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--preset base\|narrow` | none | The published pack's layers and parameters; excludes the four flags below. |
| `--tiers <dir>` | required | Directory containing `tier_500` (and `tier_2000`). |
| `--out <dir>` | required | Output directory; `quads.smaq` is written into it. |
| `--min-depth <d>` | 2 | Coarsest band. Depth 2 = quads of 10–21°. |
| `--max-depth <d>` | 7 | Finest band. Depth 7 = 0.32–0.65°, depth 8 = 0.16–0.32°. |
| `--stars-per-cell <k>` | 10 | Brightest stars kept per cell (2–28). |
| `--quads-per-cell <q>` | 8 | Quads kept per cell. 4 roughly halves a pack; 8 gives a few more true matches. |

A band at depth `d` holds quads whose longest side (AB) is in
`[side_d/√2, side_d·√2)`, where `side_d` is the mean HEALPix pixel side at that
depth. It serves fields of roughly 3–6× AB.

Build output is **deterministic**: the same tiers and flags give a
byte-identical `quads.smaq`, so a rebuilt pack can be checked against the
published one. Compare the `quads.smaq` files, not the zips: a zip also records
when it was made.

### Format version

`quads.smaq` carries a format version, currently **3**. `QuadIndex::open`
refuses any other version with an error ending in "rebuild it". Packs built by
an older solvemyastro must be rebuilt, not converted. The layout is documented
at the top of `src/index.rs`.

## Distributing packs

`solvemyastro package --index base=<dir> --index narrow=<dir> --out <publish>`
writes one zip per pack, a `.sha256` file beside each, and `index_manifest.json`.
The published one is at <https://artfrom.space/catalogs/index_manifest.json>:

```json
{
  "version": 1,
  "format": 3,
  "catalog_epoch": 2016.0,
  "packs": [
    { "name": "base",   "zip": "index_base.zip",   "sha256": "index_base.zip.sha256",
      "dir": "base",   "size_bytes": 147079192, "min_fov_deg": 1.295603060517508 },
    { "name": "narrow", "zip": "index_narrow.zip", "sha256": "index_narrow.zip.sha256",
      "dir": "narrow", "size_bytes": 235801556, "min_fov_deg": 0.647801530258754 }
  ]
}
```

- **`format`** lets a program skip packs it cannot open. Compare it with
  `solvemyastro::index::FORMAT_VERSION`.
- **`min_fov_deg`** equals `QuadIndex::min_fov_deg()`, so a program can explain
  what each pack adds.
- **`sha256`** names the checksum file, it is not the checksum.
- `solvemyastro::manifest` has the types to read it with.
- **Compression.** The file compresses only modestly: gzip takes base from
  147 to 129 MB and narrow from 236 to 205 MB. `package` therefore stores the file
  in the zip uncompressed.

## Using it from the CLI

```
solvemyastro solve <image> --tiers <catalog dir> \
    --index <index dir>/base --index <index dir>/narrow [--json]
```

`--index` may be repeated. `--catalog <dir>` (a single cache) works too.
Hints are optional:

| Flag | Meaning |
|------|---------|
| `--ra <deg>`, `--dec <deg>` | Position hint. |
| `--fov <deg>` or `--scale <arcsec/px>` | Scale hint. |
| `--radius <deg>` | Search radius around the position hint. |
| `--epoch <year>` | Observation epoch. |

Example: one 3° M42 frame solved blind takes 9.9 s without `--index` and 3.7 s
with both packs, reading the file included.

## Using it from the library

Open the packs once and keep them for the life of the process. Then pass them
to `solve_with_index` instead of `solve`.

```rust
use solvemyastro::{solve_with_index, Caches, QuadIndex, SolveConfig, SolveHints, StarCache};

// At startup. Opening only maps the file; nothing is read or rebuilt.
let tiers: Vec<StarCache> = ["tier_500", "tier_2000", "tier_5000", "tier_8000"]
    .iter()
    .map(|t| StarCache::open(&catalog_dir.join(t)))
    .collect::<anyhow::Result<_>>()?;
let packs: Vec<QuadIndex> = ["base", "narrow"]
    .iter()
    .map(|p| index_dir.join(p))
    .filter(|d| d.join(solvemyastro::index::INDEX_FILE).is_file())
    .filter_map(|d| match QuadIndex::open(&d) {
        Ok(ix) => Some(ix),
        Err(e) => {
            // Wrong format version or a damaged file: solve without this
            // pack rather than fail, and offer a re-download.
            tracing::warn!(error = %e, "quad index unavailable");
            None
        }
    })
    .collect();

// Per solve.
let tier_refs: Vec<&StarCache> = tiers.iter().collect();
let index_refs: Vec<&QuadIndex> = packs.iter().collect();
let solution = solve_with_index(
    &image_path,
    &hints, // SolveHints; any field may be None
    &Caches::layered(&tier_refs),
    &index_refs, // may be empty: then this is exactly `solve`
    &SolveConfig::default(),
    Some(&cancel_flag),
)?;
```

### Lifetime and threading

- **Thread safety.** `QuadIndex` is `Send + Sync` and read-only. One opened
  set of packs can serve concurrent solves on several threads.
- **Memory.** The file is memory-mapped. Memory use is whatever pages the OS
  keeps cached; no copy is made.
- **Keep it open.** Opening is cheap, so reopening per solve also works.
  Keeping it open just avoids repeating it; the OS page cache is what makes
  later solves fast either way.
- **Cold start.** The first blind solve after a reboot faults in index pages
  from disk. This was not measured. Estimate: well under a second on an SSD,
  seconds on a slow disk. Reading the file once in the background at startup
  warms it.

### When the index is used

`solve_with_index` decides per solve, from the hints:

| Hints | Index used? | Scale range searched |
|-------|-------------|----------------------|
| position + scale | after the search around the position found nothing: whole sky | hint ÷5 … ×5 |
| position only | yes; matches far from the hint are dropped | 0.1–120″/px |
| scale only | yes, whole sky | hint ÷5 … ×5 |
| none | yes, whole sky | 0.1–120″/px |

`SolveHints::fov_deg` counts as a scale hint. The position filter keeps
centres within `search_radius_deg` plus one field width of the hint.

After an index that found nothing, the search around the position runs once more on every
detection, elongated ones included. The scale-recovery steps of `solve` follow only when the
hinted field is narrower than the packs serve (`QuadIndex::min_fov_deg`), and no step walks the
whole sky.

`SolveConfig::whole_sky_without_index = false` is for a program that always ships the packs: a
solve that is given none then ends with a `SolveFailure` instead of walking the whole sky for
minutes. Around a position it searches as usual.

`SolveConfig::walk_whole_sky = false` goes further: also after an index that found nothing the
sky is not walked, where the default still looks for fields of 6° and wider. A blind solve then
ends in the time and the memory of the index search.

### Behaviour

1. Image quads are built from the 150 brightest stars, brightest first, and
   looked up in every band of every pack (both mirror parities). The budget is
   1 M lookups, about a second.
2. The first 16 hypotheses are verified directly. After that, a hypothesis is
   verified only once a second, independent match agrees with it (same centre,
   scale, rotation and parity). Chance matches scatter; a true field repeats.
3. Verification is the same pipeline as the spiral: seed inliers and log-odds,
   refit, SIP, then the decision: the Bayes factor of the final WCS over the
   image stars, accepted at 10^9 to 1 (`log10_odds` ≥ 9). The SIP step is
   judged by the stars the final fit rests on: it is skipped when they fill one
   row or one column of a 3x3 grid over the frame, and a fit with a linear term
   above 0.01 is discarded where they leave part of the frame uncovered.
4. If no hypothesis verifies, the spiral runs only where the index did not
   look:
   - rungs of 6° and wider, which catch wide lenses whose distortion defeats
     4-star hypotheses, when the hinted field is that wide or no scale is given;
   - with a position hint only, the rungs finer than the packs reach.

   A frame nothing can solve blind then fails in 10 to 20 s instead of minutes.
   With hints the retries add to that.

Cancellation (`cancel` set to `true`) is checked each time the search moves
on to the next image star and before each verification.

### What to expect

Measured blind, i.e. no hints, with both packs:

| Set | Result |
|-----|--------|
| 37 real frames of the benchmark | All solved, 0.2–3.6 s each. |
| 33 synthetic frames, 50–2000 mm | All in the right field, one of them (50 mm) imprecise. 0.1–0.6 s each. |
| 3 synthetic, 3000 mm (0.45°) | 2 solved, 1 failed after 17 s. |
| 3 synthetic, 4000 mm (0.34°) | None solved, each failed after about 11 s. With position and scale all 3 solve. |
| 3 synthetic, 35 mm (38°, barrel distortion) | 2 solved, 1 failed after 18 s. With position and scale all 3 solve. |

No solution was wrong. Measured with 0.4.2 and the four tiers, on 7 threads of a
desktop computer.

### Logging

| Level | Event | Fields |
|-------|-------|--------|
| `debug` | `quad-index search` | `hypotheses`, `rejected`, `queries_at_last_hypothesis`, `search_ms`, `verify_ms`, `solved` |
| `debug` | `solve decision` | Per verified candidate: `log10_odds`, `reference_stars`, `reference_mag_limit`, `test_stars`, `peak_rank`, `scan_matched`, `hypotheses`, `required_log10_odds`. |
| `info` | `solve succeeded` | Carries `path = "index"` when the index found the solution. |
| `warn` | `quad-index search found nothing — ...` | `index_min_fov_deg`, `spiral_rungs`: the spiral takes over. |

## Testing with an index

In a clone of the [repository](https://github.com/eg013ra1n/solvemyastro):

```
SOLVEMYASTRO_SYNTH_DIR=<synthetic frames> SOLVEMYASTRO_TIER_DIR=<catalog dir> \
SOLVEMYASTRO_INDEX_DIR=<index dir>/base:<index dir>/narrow SYNTH_MODE=blind \
  cargo test --release --test synth_bench -- --ignored --nocapture
```

- `SOLVEMYASTRO_INDEX_DIR` takes a `:`-separated list of pack directories.
- `SYNTH_MODE` selects `hinted`, `position`, `scale` or `blind`.
- The gate fails on any wrong solution.
- Synthetic frames come from `cargo run --release --example synth_fields`
  (see README).

## Limitations

- **Narrow fields.** Fields under ~0.5° need a depth-9 pack, not built yet
  (estimated ~1 GB). They need its stars from `tier_2000` and deeper.
- **Distortion.** Heavy distortion (fisheye, ultra-wide) is out of scope. The
  4-star hypothesis assumes a near-gnomonic lens across the quad.
- **Version coupling.** Index and catalog are built from the same Gaia epoch
  (J2016). Quads use catalog positions without proper motion; verification
  uses the tiers with proper motion applied to the observation epoch.
