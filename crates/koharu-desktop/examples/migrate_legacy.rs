//! Migrates all legacy `.khrproj` folders in a Koharu projects directory into
//! upstream `.khr` SQLite project files.
//!
//! Usage:
//!   cargo run -p koharu-desktop --example migrate_legacy -- <projects_dir>

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let target = args
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: migrate_legacy <projects_dir>"))?;
    let count = koharu_desktop::migrate_legacy_projects(&target)?;
    println!("Migrated {count} legacy .khrproj project(s) in {}", target.display());
    Ok(())
}
