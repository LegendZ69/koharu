//! Persistent undo/redo history: bidirectional diffs between consecutive
//! project states and an incremental digest that detects edits made by builds
//! that do not write the history tables.

use std::io::{Read as _, Write as _};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use imbl::{OrdMap, ordmap::DiffItem};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Hash, LayerId, Meta, Page, PageId, Project, Result,
    project::{TileMap, ids},
    tiles,
};

/// Upper bound on decompressed diff bytes when reading from disk.
const MAX_DIFF_BYTES: u64 = 64 * 1024 * 1024;

/// A bidirectional diff between two consecutive project states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct StepDiff {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<(Meta, Meta)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<(Vec<PageId>, Vec<PageId>)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pages: Vec<PageDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiles: Vec<TileDiff>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PageDiff {
    pub id: PageId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Page>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Page>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TileDiff {
    pub layer: LayerId,
    pub x: i32,
    pub y: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Hash>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Hash>,
}

impl StepDiff {
    /// Computes the minimal bidirectional diff from `before` to `after` in
    /// O(changed) via `OrdMap::diff`.
    pub(crate) fn between(before: &Project, after: &Project) -> Self {
        let meta = (before.meta != after.meta)
            .then(|| (before.meta.clone(), after.meta.clone()));
        let order = (before.order != after.order)
            .then(|| (before.order.iter().copied().collect(), after.order.iter().copied().collect()));

        let mut pages = Vec::new();
        for item in before.pages.diff(&after.pages) {
            match item {
                DiffItem::Add(id, after_page) => pages.push(PageDiff {
                    id: *id,
                    before: None,
                    after: Some(after_page.clone()),
                }),
                DiffItem::Remove(id, before_page) => pages.push(PageDiff {
                    id: *id,
                    before: Some(before_page.clone()),
                    after: None,
                }),
                DiffItem::Update { old, new } => pages.push(PageDiff {
                    id: *new.0,
                    before: Some(old.1.clone()),
                    after: Some(new.1.clone()),
                }),
            }
        }

        let mut tile_diffs = Vec::new();
        let empty = OrdMap::new();
        for item in before.tiles.diff(&after.tiles) {
            let (layer, old, new): (LayerId, &TileMap, &TileMap) = match item {
                DiffItem::Add(layer, new) => (*layer, &empty, new),
                DiffItem::Update { old, new } => (*new.0, old.1, new.1),
                DiffItem::Remove(layer, old) => (*layer, old, &empty),
            };
            for tile_item in old.diff(new) {
                match tile_item {
                    DiffItem::Add((x, y), hash) => tile_diffs.push(TileDiff {
                        layer,
                        x: *x,
                        y: *y,
                        before: None,
                        after: Some(*hash),
                    }),
                    DiffItem::Remove((x, y), hash) => tile_diffs.push(TileDiff {
                        layer,
                        x: *x,
                        y: *y,
                        before: Some(*hash),
                        after: None,
                    }),
                    DiffItem::Update { old, new } => tile_diffs.push(TileDiff {
                        layer,
                        x: new.0.0,
                        y: new.0.1,
                        before: Some(*old.1),
                        after: Some(*new.1),
                    }),
                }
            }
        }

        Self {
            meta,
            order,
            pages,
            tiles: tile_diffs,
        }
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let json = serde_json::to_vec(self).map_err(Error::corrupt)?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&json)?;
        Ok(encoder.finish()?)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
        let mut decoder = ZlibDecoder::new(bytes).take(MAX_DIFF_BYTES + 1);
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw).map_err(Error::corrupt)?;
        if raw.len() as u64 > MAX_DIFF_BYTES {
            return Err(Error::corrupt("history step diff exceeds size limit"));
        }
        let diff: Self = serde_json::from_slice(&raw).map_err(Error::corrupt)?;
        let fits = |at: i32| i32::try_from(i64::from(at) * tiles::SIZE).is_ok();
        for tile in &diff.tiles {
            if !fits(tile.x) || !fits(tile.y) {
                return Err(Error::corrupt("history tile sits out of range"));
            }
        }
        Ok(diff)
    }

    /// Reconstructs the `before` project given `after`.
    pub(crate) fn apply_backward(&self, after: &Project) -> Result<Project> {
        self.apply(after, false)
    }

    /// Reconstructs the `after` project given `before`.
    pub(crate) fn apply_forward(&self, before: &Project) -> Result<Project> {
        self.apply(before, true)
    }

    fn apply(&self, base: &Project, forward: bool) -> Result<Project> {
        let mut next = base.clone();

        if let Some((before, after)) = &self.meta {
            let (expected, target) = if forward {
                (before, after)
            } else {
                (after, before)
            };
            if &next.meta != expected {
                return Err(Error::corrupt("history meta mismatch"));
            }
            next.meta = target.clone();
        }

        if let Some((before, after)) = &self.order {
            let (expected, target) = if forward {
                (before, after)
            } else {
                (after, before)
            };
            let current: Vec<PageId> = next.order.iter().copied().collect();
            if &current != expected {
                return Err(Error::corrupt("history page order mismatch"));
            }
            next.order = target.iter().copied().collect();
        }

        for page_diff in &self.pages {
            let (expected, target) = if forward {
                (&page_diff.before, &page_diff.after)
            } else {
                (&page_diff.after, &page_diff.before)
            };
            if next.pages.get(&page_diff.id) != expected.as_ref() {
                return Err(Error::corrupt("history page mismatch"));
            }
            if let Some(removed) = next.pages.remove(&page_diff.id) {
                for id in ids(&removed.layers) {
                    next.index.remove(&id);
                }
            }
            if let Some(inserted) = target {
                if inserted.id != page_diff.id {
                    return Err(Error::corrupt("history page id mismatch"));
                }
                for id in ids(&inserted.layers) {
                    next.index.insert(id, page_diff.id);
                }
                next.pages.insert(page_diff.id, inserted.clone());
            }
        }

        for tile_diff in &self.tiles {
            let (expected, target) = if forward {
                (tile_diff.before, tile_diff.after)
            } else {
                (tile_diff.after, tile_diff.before)
            };
            let current = next
                .tiles
                .get(&tile_diff.layer)
                .and_then(|map| map.get(&(tile_diff.x, tile_diff.y)))
                .copied();
            if current != expected {
                return Err(Error::corrupt("history tile mismatch"));
            }
            match target {
                Some(hash) => {
                    next.tiles
                        .entry(tile_diff.layer)
                        .or_default()
                        .insert((tile_diff.x, tile_diff.y), hash);
                }
                None => {
                    if let Some(map) = next.tiles.get_mut(&tile_diff.layer) {
                        map.remove(&(tile_diff.x, tile_diff.y));
                        if map.is_empty() {
                            next.tiles.remove(&tile_diff.layer);
                        }
                    }
                }
            }
        }

        Ok(next)
    }
}

/// An incremental order-independent digest of a project's content (excluding
/// `project.id`, so duplicating a project preserves its history validity).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectDigest {
    meta: [u8; 32],
    order: [u8; 32],
    pages_xor: [u8; 32],
    tiles_xor: [u8; 32],
}

impl ProjectDigest {
    pub(crate) fn of(project: &Project) -> Self {
        let mut pages_xor = [0u8; 32];
        for (id, page) in &project.pages {
            xor_assign(&mut pages_xor, &hash_page(*id, page));
        }
        let mut tiles_xor = [0u8; 32];
        for (layer, map) in &project.tiles {
            for (&(x, y), &hash) in map {
                xor_assign(&mut tiles_xor, &hash_tile(*layer, x, y, hash));
            }
        }
        Self {
            meta: hash_json("meta", &project.meta),
            order: hash_json("order", &project.order),
            pages_xor,
            tiles_xor,
        }
    }

    /// Updates the digest incrementally in O(changed) from `before` to `after`.
    pub(crate) fn update(&mut self, before: &Project, after: &Project) {
        if before.meta != after.meta {
            self.meta = hash_json("meta", &after.meta);
        }
        if before.order != after.order {
            self.order = hash_json("order", &after.order);
        }
        for item in before.pages.diff(&after.pages) {
            match item {
                DiffItem::Add(id, page) => {
                    xor_assign(&mut self.pages_xor, &hash_page(*id, page));
                }
                DiffItem::Remove(id, page) => {
                    xor_assign(&mut self.pages_xor, &hash_page(*id, page));
                }
                DiffItem::Update { old, new } => {
                    xor_assign(&mut self.pages_xor, &hash_page(*old.0, old.1));
                    xor_assign(&mut self.pages_xor, &hash_page(*new.0, new.1));
                }
            }
        }
        let empty = OrdMap::new();
        for item in before.tiles.diff(&after.tiles) {
            let (layer, old, new): (LayerId, &TileMap, &TileMap) = match item {
                DiffItem::Add(layer, new) => (*layer, &empty, new),
                DiffItem::Update { old, new } => (*new.0, old.1, new.1),
                DiffItem::Remove(layer, old) => (*layer, old, &empty),
            };
            for tile_item in old.diff(new) {
                match tile_item {
                    DiffItem::Add((x, y), hash) => {
                        xor_assign(&mut self.tiles_xor, &hash_tile(layer, *x, *y, *hash));
                    }
                    DiffItem::Remove((x, y), hash) => {
                        xor_assign(&mut self.tiles_xor, &hash_tile(layer, *x, *y, *hash));
                    }
                    DiffItem::Update { old, new } => {
                        xor_assign(&mut self.tiles_xor, &hash_tile(layer, old.0.0, old.0.1, *old.1));
                        xor_assign(&mut self.tiles_xor, &hash_tile(layer, new.0.0, new.0.1, *new.1));
                    }
                }
            }
        }
    }

    pub(crate) fn hash(&self) -> Hash {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"koharu-scene-history-v1");
        hasher.update(&self.meta);
        hasher.update(&self.order);
        hasher.update(&self.pages_xor);
        hasher.update(&self.tiles_xor);
        hasher.finalize().into()
    }
}

fn xor_assign(acc: &mut [u8; 32], item: &[u8; 32]) {
    for (a, b) in acc.iter_mut().zip(item.iter()) {
        *a ^= *b;
    }
}

fn hash_json(tag: &str, value: &impl Serialize) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(tag.as_bytes());
    hasher.update(&[0]);
    let bytes = serde_json::to_vec(value).expect("project values serialize");
    hasher.update(&bytes);
    *hasher.finalize().as_bytes()
}

fn hash_page(id: PageId, page: &Page) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"page\0");
    hasher.update(id.to_string().as_bytes());
    hasher.update(&[0]);
    let bytes = serde_json::to_vec(page).expect("page serializes");
    hasher.update(&bytes);
    *hasher.finalize().as_bytes()
}

fn hash_tile(layer: LayerId, x: i32, y: i32, hash: Hash) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"tile\0");
    hasher.update(layer.to_string().as_bytes());
    hasher.update(&x.to_le_bytes());
    hasher.update(&y.to_le_bytes());
    hasher.update(hash.as_bytes());
    *hasher.finalize().as_bytes()
}
