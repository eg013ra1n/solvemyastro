//! Helpers shared by several integration-test binaries. Each binary uses some
//! of them, so unused-item warnings are off for the whole module.
#![allow(dead_code)]

pub mod frame;
#[cfg(feature = "catalog")]
pub mod gaia_fixture;
