//! The two manifests of a publish folder: `manifest.json` for the density tiers
//! and `index_manifest.json` for the quad-index packs. `solvemyastro package`
//! writes them; a program that downloads catalogs reads them.

use serde::{Deserialize, Serialize};

/// The tier manifest's file name.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The quad-index pack manifest's file name.
pub const INDEX_MANIFEST_FILE: &str = "index_manifest.json";

/// One density tier in `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestTier {
    /// Stars per square degree, the tiers before this one included.
    pub density: u32,
    /// File name of the zip.
    pub zip: String,
    /// File name of the zip's SHA-256 sidecar.
    pub sha256: String,
    /// Folder the zip holds `stars.smac` in.
    pub dir: String,
    /// Size of the zip.
    pub size_bytes: u64,
    /// Narrowest field, degrees, the tier is meant for: a guide for what to
    /// download, not a limit the solver applies.
    pub min_fov_deg: f64,
}

/// `manifest.json`: the published density tiers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    /// Version of the manifest's own layout: 1.
    pub version: u32,
    /// Julian year of the catalog positions.
    pub catalog_epoch: f64,
    /// The tiers, sparse to dense.
    pub tiers: Vec<ManifestTier>,
}

impl Manifest {
    /// Parse a `manifest.json` byte slice.
    pub fn from_json_slice(bytes: &[u8]) -> anyhow::Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }
}

/// One quad-index pack in `index_manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexManifestPack {
    /// Short pack name (`base`, `narrow`), also its folder.
    pub name: String,
    /// File name of the zip.
    pub zip: String,
    /// File name of the zip's SHA-256 sidecar.
    pub sha256: String,
    /// Folder the zip holds `quads.smaq` in.
    pub dir: String,
    /// Size of the zip.
    pub size_bytes: u64,
    /// [`QuadIndex::min_fov_deg`](crate::QuadIndex::min_fov_deg) of the pack.
    pub min_fov_deg: f64,
}

/// `index_manifest.json`: the published quad-index packs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexManifest {
    /// Version of the manifest's own layout: 1.
    pub version: u32,
    /// [`FORMAT_VERSION`](crate::index::FORMAT_VERSION) the packs were built
    /// with. A crate with another one cannot open them.
    pub format: u32,
    /// Julian year of the catalog positions.
    pub catalog_epoch: f64,
    /// The packs.
    pub packs: Vec<IndexManifestPack>,
}

impl IndexManifest {
    /// Parse an `index_manifest.json` byte slice.
    pub fn from_json_slice(bytes: &[u8]) -> anyhow::Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_manifest_shape() {
        let json = br#"{
          "version": 1, "catalog_epoch": 2016.0,
          "tiers": [
            {"density":500,"zip":"tier_500.zip","sha256":"tier_500.zip.sha256",
             "dir":"tier_500","size_bytes":578617584,"min_fov_deg":0.6},
            {"density":2000,"zip":"tier_2000.zip","sha256":"tier_2000.zip.sha256",
             "dir":"tier_2000","size_bytes":1733296370,"min_fov_deg":0.3}
          ]
        }"#;
        let m = Manifest::from_json_slice(json).unwrap();
        assert_eq!(m.version, 1);
        assert_eq!(m.tiers.len(), 2);
        assert_eq!(m.tiers[0].density, 500);
        assert_eq!(m.tiers[1].min_fov_deg, 0.3);
        // round-trips
        let back = Manifest::from_json_slice(&serde_json::to_vec(&m).unwrap()).unwrap();
        assert_eq!(back.tiers[0].zip, "tier_500.zip");
    }

    #[test]
    fn parses_index_manifest_shape() {
        let json = br#"{
          "version": 1, "format": 3, "catalog_epoch": 2016.0,
          "packs": [
            { "name": "base",   "zip": "index_base.zip",   "sha256": "index_base.zip.sha256",
              "dir": "base",   "size_bytes": 147079024, "min_fov_deg": 1.3 },
            { "name": "narrow", "zip": "index_narrow.zip", "sha256": "index_narrow.zip.sha256",
              "dir": "narrow", "size_bytes": 235801384, "min_fov_deg": 0.65 }
          ]
        }"#;
        let m = IndexManifest::from_json_slice(json).unwrap();
        assert_eq!((m.version, m.format), (1, 3));
        assert_eq!(m.packs.len(), 2);
        assert_eq!(m.packs[0].name, "base");
        assert_eq!(m.packs[1].min_fov_deg, 0.65);
        assert_eq!(m.packs[1].size_bytes, 235_801_384);
        let back = IndexManifest::from_json_slice(&serde_json::to_vec(&m).unwrap()).unwrap();
        assert_eq!(back.packs[1].zip, "index_narrow.zip");
        assert!(IndexManifest::from_json_slice(br#"{"version":1}"#).is_err());
    }
}
