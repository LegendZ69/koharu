//! Migration of legacy v0.83.5 `.khrproj` folder projects (`KHRSTATE` + blobs)
//! into upstream `.khr` SQLite project files (`koharu-scene` v1.6.0).

mod bubble;

use std::{
    collections::{BTreeMap, HashMap},
    io::Cursor,
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context as _, Result, anyhow, bail};
use image::{
    ExtendedColorType, GenericImageView as _, ImageEncoder as _, ImageFormat, ImageReader,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use koharu_scene::{
    Align, Anchor, Attributes, Balloon, Blend, Block, Bounds, CharStyle, Content, Direction, Edit,
    Fit, Frame, Group, Hash, Image, Kernel, LanguageIdentifier, Layer, LayerId, Mask, Meta,
    NewLayer, Offset, Op, Opacity, Path as ScenePath, PathFit, Projection, Raster, Rect, Ref,
    Rgba, RichText, Role, Session, Size, Text, TextStyle, Transform, Uuid,
};
use kurbo::{Affine, BezPath, Point};
use revision::{DeserializeRevisioned, Revisioned, SerializeRevisioned, revisioned};

pub const LEGACY_EXTENSION: &str = "khrproj";

const MAGIC: &[u8; 8] = b"KHRSTATE";
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 8 + 4 + 8 + 32;
const MAX_STATE_BYTES: usize = 512 * 1024 * 1024;

// ============================================================================
// Legacy v0.83.5 binary storage & scene schemas
// ============================================================================

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct DocumentId(Uuid);

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct LegacyRevision(u64);

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct BlobId([u8; 32]);

impl BlobId {
    fn hex(self) -> String {
        blake3::Hash::from_bytes(self.0).to_hex().to_string()
    }
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct EntityId(Uuid);

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct RelationId(Uuid);

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct ProducerId(String);

#[revisioned(revision = 1)]
#[derive(Clone, Debug)]
struct StoredStorageState {
    #[allow(dead_code)]
    document: DocumentId,
    revision: LegacyRevision,
    #[allow(dead_code)]
    blobs: Vec<BlobId>,
    payload: Vec<u8>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct ComponentKey {
    kind: String,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, PartialEq)]
struct StoredComponent {
    schema: u32,
    payload: Vec<u8>,
    record_refs: Vec<EntityId>,
    blob_refs: Vec<BlobId>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, PartialEq)]
struct StoredComponentEntry {
    key: ComponentKey,
    value: StoredComponent,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug)]
struct StoredEntity {
    id: EntityId,
    parent: Option<EntityId>,
    components: Vec<StoredComponentEntry>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug)]
struct StoredPage {
    id: EntityId,
    #[allow(dead_code)]
    epoch: u64,
    entities: Vec<StoredEntity>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct Generation {
    producer: ProducerId,
    model: Option<String>,
    confidence: Option<f32>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
enum Origin {
    User,
    Generated(Generation),
}

#[derive(Clone, Debug, PartialEq)]
struct Authored<T> {
    value: T,
    origin: Origin,
}

impl<T: Revisioned> Revisioned for Authored<T> {
    fn revision() -> u16 {
        1
    }
}

impl<T: SerializeRevisioned> SerializeRevisioned for Authored<T> {
    fn serialize_revisioned<W: std::io::Write>(
        &self,
        writer: &mut W,
    ) -> std::result::Result<(), revision::Error> {
        self.value.serialize_revisioned(writer)?;
        self.origin.serialize_revisioned(writer)
    }
}

impl<T: DeserializeRevisioned> DeserializeRevisioned for Authored<T> {
    fn deserialize_revisioned<R: std::io::Read>(
        reader: &mut R,
    ) -> std::result::Result<Self, revision::Error> {
        Ok(Self {
            value: T::deserialize_revisioned(reader)?,
            origin: Origin::deserialize_revisioned(reader)?,
        })
    }
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct RelationKind(String);

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct Relation {
    origin: Origin,
    kind: RelationKind,
    source: EntityId,
    target: EntityId,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug)]
struct StoredRelation {
    #[allow(dead_code)]
    id: RelationId,
    value: Relation,
    #[allow(dead_code)]
    components: Vec<StoredComponentEntry>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug)]
struct StoredSceneState {
    #[allow(dead_code)]
    page_order_epoch: u64,
    #[allow(dead_code)]
    project_components: Vec<StoredComponentEntry>,
    pages: Vec<StoredPage>,
    relations: Vec<StoredRelation>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct LanguageTag(String);

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct PageComponent {
    #[allow(dead_code)]
    label: String,
    width: f64,
    height: f64,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, PartialEq)]
struct AssetMetadata {
    width: Option<u32>,
    height: Option<u32>,
    attributes: BTreeMap<String, String>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct Asset {
    origin: Origin,
    blob: BlobId,
    media_type: String,
    metadata: AssetMetadata,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct AssetRole(String);

#[revisioned(revision = 1)]
#[derive(Clone, Debug, Default, PartialEq)]
struct AssetsComponent {
    values: BTreeMap<AssetRole, Asset>,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct ScenePoint {
    x: f64,
    y: f64,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct GeometryComponent {
    origin: Origin,
    points: Vec<ScenePoint>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct VisibilityComponent {
    origin: Origin,
    visible: bool,
    opacity: f32,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum RasterLayerKind {
    Cleanup,
    Paint,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct RasterLayerComponent {
    origin: Origin,
    name: String,
    kind: RasterLayerKind,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TextLayoutKind {
    Point,
    Paragraph,
}

#[revisioned(revision = 2)]
#[derive(Clone, Debug, PartialEq)]
struct TextLayoutComponent {
    origin: Origin,
    kind: TextLayoutKind,
    #[revision(start = 2)]
    angle_degrees: Option<f32>,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TextAlignment {
    Start,
    Center,
    End,
    Justify,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum WritingMode {
    Horizontal,
    Vertical,
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum FontStyle {
    Normal,
    Italic,
    Oblique,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct TypographyComponent {
    origin: Origin,
    preferred_font: Option<String>,
    font_weight: Option<u16>,
    font_style: Option<FontStyle>,
    size: Option<f32>,
    auto_fit: bool,
    color: Option<[u8; 4]>,
    stroke_color: Option<[u8; 4]>,
    stroke_width: Option<f32>,
    alignment: Option<TextAlignment>,
    writing_mode: Option<WritingMode>,
    extensions: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq)]
struct SourceTextComponent {
    text: Authored<String>,
    language: Option<LanguageTag>,
}

impl Revisioned for SourceTextComponent {
    fn revision() -> u16 {
        1
    }
}

impl DeserializeRevisioned for SourceTextComponent {
    fn deserialize_revisioned<R: std::io::Read>(
        reader: &mut R,
    ) -> std::result::Result<Self, revision::Error> {
        Ok(Self {
            text: Authored::deserialize_revisioned(reader)?,
            language: Option::deserialize_revisioned(reader)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TranslationComponent {
    text: Authored<String>,
    language: Option<LanguageTag>,
}

impl Revisioned for TranslationComponent {
    fn revision() -> u16 {
        1
    }
}

impl DeserializeRevisioned for TranslationComponent {
    fn deserialize_revisioned<R: std::io::Read>(
        reader: &mut R,
    ) -> std::result::Result<Self, revision::Error> {
        Ok(Self {
            text: Authored::deserialize_revisioned(reader)?,
            language: Option::deserialize_revisioned(reader)?,
        })
    }
}

#[revisioned(revision = 1)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
enum TextDirection {
    #[default]
    Auto,
    Horizontal,
    Vertical,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct OcrAnalysisComponent {
    origin: Origin,
    direction: TextDirection,
    confidence: Option<f32>,
    line_boundaries: Vec<[ScenePoint; 4]>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct RegionKind(String);

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct RegionComponent {
    origin: Origin,
    kind: RegionKind,
    label: Option<String>,
}

#[revisioned(revision = 1)]
#[derive(Clone, Debug, PartialEq)]
struct GroupComponent {
    origin: Origin,
    name: String,
}

const KIND_PAGE: &str = "dev.koharu.page";
const KIND_ASSETS: &str = "dev.koharu.assets";
const KIND_GEOMETRY: &str = "dev.koharu.geometry";
const KIND_VISIBILITY: &str = "dev.koharu.visibility";
const KIND_GROUP: &str = "dev.koharu.group";
const KIND_RASTER_LAYER: &str = "dev.koharu.layer.raster";
const KIND_TEXT_LAYER: &str = "dev.koharu.layer.text";
const KIND_TYPOGRAPHY: &str = "dev.koharu.text.typography";
const KIND_TEXT_SOURCE: &str = "dev.koharu.text.source";
const KIND_TEXT_TRANSLATION: &str = "dev.koharu.text.translation";
const KIND_ANALYSIS_OCR: &str = "dev.koharu.analysis.ocr";
const KIND_ANALYSIS_REGION: &str = "dev.koharu.analysis.region";

const REL_PRESENTS: &str = "dev.koharu.relation.presents";
const REL_RECOGNIZED_FROM: &str = "dev.koharu.relation.recognized-from";
const REL_FITS_TO: &str = "dev.koharu.relation.fits-to";
const REL_FLOWS_IN: &str = "dev.koharu.relation.flows-in";

// ============================================================================
// Public API
// ============================================================================

/// Returns true if `path` is a legacy v0.83.5 `.khrproj` project folder.
pub fn is_legacy_project_dir(path: &Path) -> bool {
    path.is_dir()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(LEGACY_EXTENSION))
        && (path.join("state-a.khr").is_file() || path.join("state-b.khr").is_file())
}

/// Converts a legacy `.khrproj` folder into an upstream `.khr` SQLite project
/// file at `dest_khr` (which must not already exist). Writes atomically via a
/// sibling temp file so a failed conversion never leaves a corrupt `.khr`.
pub fn convert_legacy_project(legacy_dir: &Path, dest_khr: &Path, meta: Meta) -> Result<()> {
    if !is_legacy_project_dir(legacy_dir) {
        bail!(
            "{} is not a legacy .khrproj project folder",
            legacy_dir.display()
        );
    }
    if dest_khr.exists() {
        bail!("destination already exists: {}", dest_khr.display());
    }

    let parent = dest_khr
        .parent()
        .ok_or_else(|| anyhow!("destination path has no parent: {}", dest_khr.display()))?;
    fs_err::create_dir_all(parent)?;

    let (scene, modified) = load_latest_state(legacy_dir)?;

    let tmp_name = format!(".legacy-import-{}.khr", Uuid::now_v7());
    let tmp_path = parent.join(tmp_name);
    let result = (|| -> Result<()> {
        let mut session = Session::create(&tmp_path, meta)
            .with_context(|| format!("failed to create staging project {}", tmp_path.display()))?;
        populate_session(&mut session, legacy_dir, &scene)?;
        drop(session);

        // Preserve original modification timestamp when available so projects
        // retain their recent-activity order on the start view.
        if let Some(modified) = modified {
            if let Ok(file) = std::fs::OpenOptions::new().write(true).open(&tmp_path) {
                let _ = file.set_modified(modified);
            }
        }

        Session::rename(&tmp_path, dest_khr).with_context(|| {
            format!(
                "failed to move converted project into {}",
                dest_khr.display()
            )
        })?;
        Ok(())
    })();

    if result.is_err() {
        let _ = Session::remove(&tmp_path);
    }
    result
}

/// Sanitizes a legacy project stem so `Library::open` accepts it on every platform.
pub fn sanitized_project_name(raw_stem: &str) -> String {
    let trimmed = raw_stem.trim();
    let check = sanitize_filename::OptionsForCheck {
        windows: true,
        truncate: true,
    };
    if !trimmed.is_empty() && sanitize_filename::is_sanitized_with_options(trimmed, check) {
        return trimmed.to_owned();
    }
    let sanitized = sanitize_filename::sanitize_with_options(
        trimmed,
        sanitize_filename::Options {
            windows: true,
            truncate: true,
            replacement: "_",
        },
    );
    let sanitized = sanitized.trim().to_owned();
    if sanitized.is_empty() {
        "Untitled".to_owned()
    } else {
        sanitized
    }
}

/// Scans `projects_root` for any legacy `.khrproj` folders, converts those
/// without an existing `<name>.khr` file into `<name>.khr`, and moves each
/// converted `.khrproj` folder into a sibling `legacy-khrproj/` backup folder
/// so it is preserved safely without cluttering `projects/` or resurrecting
/// after deletion.
pub fn migrate_directory(projects_root: &Path, meta: &Meta) -> usize {
    let Ok(entries) = fs_err::read_dir(projects_root) else {
        return 0;
    };
    let legacy_dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|path| is_legacy_project_dir(path))
        .collect();
    if legacy_dirs.is_empty() {
        return 0;
    }

    let backup_root = projects_root
        .parent()
        .map(|p| p.join("legacy-khrproj"))
        .unwrap_or_else(|| projects_root.join(".legacy-khrproj"));

    let mut migrated = 0usize;
    for legacy_dir in legacy_dirs {
        let Some(raw_stem) = legacy_dir.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let stem = sanitized_project_name(raw_stem);
        let dest_khr = projects_root.join(format!("{stem}.{}", koharu_scene::EXTENSION));
        if dest_khr.exists() {
            // Never overwrite an existing `.khr` project.
            continue;
        }
        match convert_legacy_project(&legacy_dir, &dest_khr, meta.clone()) {
            Ok(()) => {
                migrated += 1;
                tracing::info!(
                    "migrated legacy project {} -> {}",
                    legacy_dir.display(),
                    dest_khr.display()
                );
                if let Err(err) = archive_legacy_dir(&legacy_dir, &backup_root) {
                    tracing::warn!(
                        "converted {} to {}, but could not move original folder to backup: {err:#}",
                        legacy_dir.display(),
                        dest_khr.display()
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    "failed to migrate legacy project {}: {err:#}",
                    legacy_dir.display()
                );
            }
        }
    }
    migrated
}

fn archive_legacy_dir(legacy_dir: &Path, backup_root: &Path) -> Result<()> {
    fs_err::create_dir_all(backup_root)?;
    let base_name = legacy_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project.khrproj");
    let mut target = backup_root.join(base_name);
    if target.exists() {
        let stem = legacy_dir
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("project");
        for n in 1u32..=9999 {
            let candidate = backup_root.join(format!("{stem} ({n}).{LEGACY_EXTENSION}"));
            if !candidate.exists() {
                target = candidate;
                break;
            }
        }
    }
    fs_err::rename(legacy_dir, &target)?;
    Ok(())
}

// ============================================================================
// Low-level KHRSTATE decoding
// ============================================================================

fn blob_path(root: &Path, id: BlobId) -> PathBuf {
    let hex = id.hex();
    root.join("blobs").join(&hex[..2]).join(hex)
}

fn decode_storage_state(encoded: &[u8]) -> Result<StoredStorageState> {
    if encoded.len() < HEADER_BYTES || &encoded[..8] != MAGIC {
        bail!("not a valid Koharu state file");
    }
    let version = u32::from_le_bytes(encoded[8..12].try_into()?);
    if version != FORMAT_VERSION {
        bail!("unsupported Koharu state format version {version}");
    }
    let body_len = u64::from_le_bytes(encoded[12..20].try_into()?) as usize;
    if body_len > MAX_STATE_BYTES || encoded.len() != HEADER_BYTES + body_len {
        bail!("Koharu state length mismatch");
    }
    let expected = &encoded[20..52];
    let body = &encoded[HEADER_BYTES..];
    if blake3::hash(body).as_bytes() != expected {
        bail!("Koharu state checksum mismatch");
    }
    let state: StoredStorageState =
        revision::from_slice(body).context("failed to decode StoredStorageState")?;
    Ok(state)
}

fn load_latest_state(root: &Path) -> Result<(StoredSceneState, Option<SystemTime>)> {
    let mut candidates: Vec<(StoredStorageState, Option<SystemTime>)> = Vec::new();
    let mut first_err: Option<anyhow::Error> = None;

    for filename in ["state-a.khr", "state-b.khr"] {
        let path = root.join(filename);
        if !path.is_file() {
            continue;
        }
        let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        match fs_err::read(&path)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| decode_storage_state(&bytes))
        {
            Ok(state) => candidates.push((state, modified)),
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    candidates.sort_by_key(|(state, _)| std::cmp::Reverse(state.revision));

    for (storage_state, modified) in candidates {
        match revision::from_slice::<StoredSceneState>(&storage_state.payload) {
            Ok(scene_state) => return Ok((scene_state, modified)),
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(anyhow!("failed to decode StoredSceneState: {err}"));
                }
            }
        }
    }

    Err(first_err.unwrap_or_else(|| {
        anyhow!(
            "no valid state-a.khr or state-b.khr found in {}",
            root.display()
        )
    }))
}

fn find_component<'a>(
    entries: &'a [StoredComponentEntry],
    kind: &str,
) -> Option<&'a StoredComponent> {
    entries
        .iter()
        .find(|entry| entry.key.kind == kind)
        .map(|entry| &entry.value)
}

fn decode_component<T: DeserializeRevisioned>(
    entries: &[StoredComponentEntry],
    kind: &str,
) -> Option<T> {
    let comp = find_component(entries, kind)?;
    revision::from_slice::<T>(&comp.payload).ok()
}

// ============================================================================
// Scene conversion (v0.83.5 StoredSceneState -> v1.6.0 koharu-scene Session)
// ============================================================================

fn ensure_supported_image_bytes(raw: Vec<u8>) -> Result<(Vec<u8>, u32, u32)> {
    if let Ok(reader) = ImageReader::new(Cursor::new(&raw)).with_guessed_format() {
        if matches!(
            reader.format(),
            Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP)
        ) {
            if let Ok((w, h)) = reader.into_dimensions() {
                if w > 0 && h > 0 {
                    return Ok((raw, w, h));
                }
            }
        }
    }
    let img = image::load_from_memory(&raw).context("failed to decode legacy image blob")?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        bail!("image has zero dimensions");
    }
    let rgba = img.into_rgba8();
    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Sub)
        .write_image(rgba.as_raw(), w, h, ExtendedColorType::Rgba8)
        .context("failed to re-encode legacy image blob to PNG")?;
    Ok((png, w, h))
}

fn geometry_points(geometry: &GeometryComponent) -> Vec<(f64, f64)> {
    geometry.points.iter().map(|p| (p.x, p.y)).collect()
}

fn is_chinese_or_japanese_text(text: &str) -> bool {
    text.chars().any(|ch| {
        let u = ch as u32;
        (0x3040..=0x309F).contains(&u)
            || (0x30A0..=0x30FF).contains(&u)
            || (0x31F0..=0x31FF).contains(&u)
            || (0x3100..=0x312F).contains(&u)
            || (0x31A0..=0x31BF).contains(&u)
            || (0x3400..=0x4DBF).contains(&u)
            || (0x4E00..=0x9FFF).contains(&u)
            || (0xF900..=0xFAFF).contains(&u)
            || (0x20000..=0x2FA1F).contains(&u)
    })
}

fn resolve_direction(
    text: &str,
    bounds: &Bounds,
    typography: Option<&TypographyComponent>,
    ocr: Option<&OcrAnalysisComponent>,
) -> Direction {
    let typography_mode = typography.and_then(|t| t.writing_mode).map(|mode| match mode {
        WritingMode::Horizontal => Direction::Horizontal,
        WritingMode::Vertical => Direction::Vertical,
    });
    if typography.is_some_and(|t| matches!(&t.origin, Origin::User)) {
        if let Some(mode) = typography_mode {
            return mode;
        }
    }
    if !is_chinese_or_japanese_text(text) {
        return Direction::Horizontal;
    }
    if let Some(mode) = typography_mode {
        return mode;
    }
    match ocr.map(|a| a.direction) {
        Some(TextDirection::Vertical) => Direction::Vertical,
        Some(TextDirection::Horizontal) => Direction::Horizontal,
        Some(TextDirection::Auto) | None if bounds.height > bounds.width => Direction::Vertical,
        Some(TextDirection::Auto) | None => Direction::Horizontal,
    }
}

fn rgba_from_u8(color: [u8; 4]) -> Rgba {
    Rgba([
        f32::from(color[0]) / 255.0,
        f32::from(color[1]) / 255.0,
        f32::from(color[2]) / 255.0,
        f32::from(color[3]) / 255.0,
    ])
}

fn parse_lang(tag: Option<&str>) -> LanguageIdentifier {
    tag.and_then(|s| s.trim().parse::<LanguageIdentifier>().ok())
        .unwrap_or(LanguageIdentifier::UNKNOWN)
}

fn points_to_bezpath(pts: &[(f64, f64)]) -> Option<BezPath> {
    if pts.len() < 3 || pts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return None;
    }
    let mut path = BezPath::new();
    path.move_to(Point::new(pts[0].0, pts[0].1));
    for &(x, y) in &pts[1..] {
        path.line_to(Point::new(x, y));
    }
    path.close_path();
    Some(path)
}

fn empty_mask_part() -> Layer<Mask> {
    Layer {
        id: LayerId(Uuid::now_v7()),
        name: String::new(),
        visible: true,
        locked: false,
        opacity: Opacity::OPAQUE,
        blend: Blend::Normal,
        attributes: Attributes::new(),
        content: Mask::default(),
        children: Vec::new(),
    }
}

fn empty_cleanup_part() -> Layer<Raster> {
    Layer {
        id: LayerId(Uuid::now_v7()),
        name: String::new(),
        visible: true,
        locked: false,
        opacity: Opacity::OPAQUE,
        blend: Blend::Normal,
        attributes: Attributes::new(),
        content: Raster::default(),
        children: Vec::new(),
    }
}

#[derive(Clone)]
struct ResolvedPlacement {
    frame: bubble::GeometryFrame,
    page_polygon: Option<Vec<(f64, f64)>>,
    balloon_entity: Option<EntityId>,
}

struct FlowSeed {
    layer: EntityId,
    anchor: Option<(f32, f32)>,
}

fn resolve_balloon_flows(
    page_id: EntityId,
    entity_map: &HashMap<EntityId, &StoredEntity>,
    children_map: &HashMap<EntityId, Vec<EntityId>>,
    relations_from: &HashMap<(EntityId, &str), Vec<EntityId>>,
) -> HashMap<EntityId, ResolvedPlacement> {
    let mut groups = BTreeMap::<EntityId, Vec<FlowSeed>>::new();

    fn collect_seeds(
        parent: EntityId,
        entity_map: &HashMap<EntityId, &StoredEntity>,
        children_map: &HashMap<EntityId, Vec<EntityId>>,
        relations_from: &HashMap<(EntityId, &str), Vec<EntityId>>,
        groups: &mut BTreeMap<EntityId, Vec<FlowSeed>>,
    ) {
        let Some(children) = children_map.get(&parent) else {
            return;
        };
        for &entity_id in children {
            let Some(entity) = entity_map.get(&entity_id) else {
                continue;
            };
            if decode_component::<GroupComponent>(&entity.components, KIND_GROUP).is_some() {
                collect_seeds(entity_id, entity_map, children_map, relations_from, groups);
                continue;
            }
            if decode_component::<TextLayoutComponent>(&entity.components, KIND_TEXT_LAYER)
                .is_none()
            {
                continue;
            }
            let Some(balloon) = relations_from
                .get(&(entity_id, REL_FLOWS_IN))
                .and_then(|v| v.first().copied())
            else {
                continue;
            };
            if !entity_map.contains_key(&balloon) {
                continue;
            }
            let Some(content_id) = relations_from
                .get(&(entity_id, REL_PRESENTS))
                .and_then(|v| v.first().copied())
            else {
                continue;
            };
            let Some(content_entity) = entity_map.get(&content_id) else {
                continue;
            };
            let has_text = decode_component::<TranslationComponent>(
                &content_entity.components,
                KIND_TEXT_TRANSLATION,
            )
            .is_some_and(|t| !t.text.value.trim().is_empty())
                || decode_component::<SourceTextComponent>(
                    &content_entity.components,
                    KIND_TEXT_SOURCE,
                )
                .is_some_and(|s| !s.text.value.trim().is_empty());
            if !has_text {
                continue;
            }
            let anchor = relations_from
                .get(&(content_id, REL_RECOGNIZED_FROM))
                .and_then(|v| v.first().copied())
                .and_then(|region_id| entity_map.get(&region_id))
                .and_then(|region| {
                    decode_component::<GeometryComponent>(&region.components, KIND_GEOMETRY)
                })
                .and_then(|geom| bubble::geometry_bounds(&geometry_points(&geom)))
                .map(|bounds| {
                    (
                        bounds.x + bounds.width * 0.5,
                        bounds.y + bounds.height * 0.5,
                    )
                });
            groups
                .entry(balloon)
                .or_default()
                .push(FlowSeed {
                    layer: entity_id,
                    anchor,
                });
        }
    }

    collect_seeds(
        page_id,
        entity_map,
        children_map,
        relations_from,
        &mut groups,
    );

    let mut placements = HashMap::new();
    for (balloon, seeds) in groups {
        let Some(balloon_entity) = entity_map.get(&balloon) else {
            continue;
        };
        let Some(geom) =
            decode_component::<GeometryComponent>(&balloon_entity.components, KIND_GEOMETRY)
        else {
            continue;
        };
        let pts = geometry_points(&geom);
        let Some(frame) = bubble::geometry_frame(&pts, None) else {
            continue;
        };
        let balloon_contour = bubble::contour(&pts, frame);
        let center = (
            frame.bounds.x + frame.bounds.width * 0.5,
            frame.bounds.y + frame.bounds.height * 0.5,
        );
        let anchors = seeds
            .iter()
            .map(|seed| seed.anchor.unwrap_or(center))
            .collect::<Vec<_>>();
        let cells = (seeds.len() > 1)
            .then(|| bubble::flow_cells(frame, &balloon_contour, &anchors));
        for (index, seed) in seeds.into_iter().enumerate() {
            let cell_pts: Vec<(f64, f64)> =
                if let Some(cell) = cells.as_ref().and_then(|cells| cells.get(index)) {
                    let (sin, cos) = f64::from(frame.angle_degrees).to_radians().sin_cos();
                    let half_width = f64::from(frame.bounds.width) * 0.5;
                    let half_height = f64::from(frame.bounds.height) * 0.5;
                    cell.iter()
                        .map(|&(x, y)| {
                            let dx = f64::from(x) - half_width;
                            let dy = f64::from(y) - half_height;
                            (
                                f64::from(frame.bounds.x) + half_width + dx * cos - dy * sin,
                                f64::from(frame.bounds.y) + half_height + dx * sin + dy * cos,
                            )
                        })
                        .collect()
                } else {
                    pts.clone()
                };
            let Some(cell_frame) =
                bubble::geometry_frame(&cell_pts, Some(frame.angle_degrees))
            else {
                continue;
            };
            placements.insert(
                seed.layer,
                ResolvedPlacement {
                    frame: cell_frame,
                    page_polygon: (cell_pts.len() >= 3).then_some(cell_pts),
                    balloon_entity: Some(balloon),
                },
            );
        }
    }
    placements
}

fn populate_session(session: &mut Session, legacy_dir: &Path, scene: &StoredSceneState) -> Result<()> {
    let mut relations_from: HashMap<(EntityId, &str), Vec<EntityId>> = HashMap::new();
    for rel in &scene.relations {
        relations_from
            .entry((rel.value.source, rel.value.kind.0.as_str()))
            .or_default()
            .push(rel.value.target);
    }

    let source_role = AssetRole("source".to_owned());

    for (page_index, stored_page) in scene.pages.iter().enumerate() {
        let mut entity_map: HashMap<EntityId, &StoredEntity> = HashMap::new();
        let mut children_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        for entity in &stored_page.entities {
            entity_map.insert(entity.id, entity);
            if let Some(parent) = entity.parent {
                children_map.entry(parent).or_default().push(entity.id);
            }
        }

        let root_entity = entity_map.get(&stored_page.id);
        let page_meta =
            root_entity.and_then(|e| decode_component::<PageComponent>(&e.components, KIND_PAGE));

        let mut ops: Vec<Op> = Vec::new();
        let page_ref = Ref::try_from(format!("$page_{page_index}")).unwrap();

        let source_asset = root_entity
            .and_then(|e| decode_component::<AssetsComponent>(&e.components, KIND_ASSETS))
            .and_then(|a| a.values.get(&source_role).cloned());

        let (page_w, page_h) = if let Some(asset) = source_asset {
            let path = blob_path(legacy_dir, asset.blob);
            if let Ok(raw) = fs_err::read(&path) {
                let (bytes, w, h) = ensure_supported_image_bytes(raw)
                    .with_context(|| format!("page {} background image", page_index + 1))?;
                let hash = Hash::of(&bytes);
                ops.push(Op::AddFile { bytes });
                ops.push(Op::AddPage {
                    id: Some(page_ref.clone()),
                    index: page_index,
                    name: None,
                    size: None,
                    background: Some(hash),
                    region: None,
                });
                (w, h)
            } else {
                let w = page_meta.as_ref().map(|p| p.width.round().max(1.0) as u32).unwrap_or(1);
                let h = page_meta.as_ref().map(|p| p.height.round().max(1.0) as u32).unwrap_or(1);
                ops.push(Op::AddPage {
                    id: Some(page_ref.clone()),
                    index: page_index,
                    name: None,
                    size: Some(Size { width: w, height: h }),
                    background: None,
                    region: None,
                });
                (w, h)
            }
        } else {
            let w = page_meta.as_ref().map(|p| p.width.round().max(1.0) as u32).unwrap_or(1);
            let h = page_meta.as_ref().map(|p| p.height.round().max(1.0) as u32).unwrap_or(1);
            ops.push(Op::AddPage {
                id: Some(page_ref.clone()),
                index: page_index,
                name: None,
                size: Some(Size { width: w, height: h }),
                background: None,
                region: None,
            });
            (w, h)
        };

        let balloon_flows = resolve_balloon_flows(
            stored_page.id,
            &entity_map,
            &children_map,
            &relations_from,
        );

        let mut next_label_id = 0usize;
        let mut created_balloons: HashMap<EntityId, (Ref, usize)> = HashMap::new();
        let mut top_child_count = 0usize;

        #[allow(clippy::too_many_arguments)]
        fn emit_children(
            parent_entity: EntityId,
            parent_ref: Option<&Ref>,
            parent_child_count: &mut usize,
            page_ref: &Ref,
            page_w: u32,
            page_h: u32,
            legacy_dir: &Path,
            source_role: &AssetRole,
            entity_map: &HashMap<EntityId, &StoredEntity>,
            children_map: &HashMap<EntityId, Vec<EntityId>>,
            relations_from: &HashMap<(EntityId, &str), Vec<EntityId>>,
            balloon_flows: &HashMap<EntityId, ResolvedPlacement>,
            created_balloons: &mut HashMap<EntityId, (Ref, usize)>,
            next_label_id: &mut usize,
            ops: &mut Vec<Op>,
        ) {
            let Some(children) = children_map.get(&parent_entity) else {
                return;
            };
            for &entity_id in children {
                let Some(entity) = entity_map.get(&entity_id) else {
                    continue;
                };
                let vis = decode_component::<VisibilityComponent>(&entity.components, KIND_VISIBILITY);
                let visible = vis.as_ref().map(|v| v.visible).unwrap_or(true);
                let opacity_f = vis
                    .as_ref()
                    .map(|v| v.opacity.clamp(0.0, 1.0))
                    .unwrap_or(1.0);
                let opacity = Opacity::try_from(opacity_f).unwrap_or(Opacity::OPAQUE);

                // Group container
                if let Some(group) = decode_component::<GroupComponent>(&entity.components, KIND_GROUP)
                {
                    let label = Ref::try_from(format!("$l{}", *next_label_id)).unwrap();
                    *next_label_id += 1;
                    ops.push(Op::AddLayer {
                        id: Some(label.clone()),
                        page: page_ref.clone(),
                        parent: parent_ref.cloned(),
                        index: *parent_child_count,
                        layer: Box::new(NewLayer {
                            name: group.name,
                            visible,
                            locked: false,
                            opacity,
                            blend: None,
                            attributes: Attributes::new(),
                            content: Content::Group(Group {}),
                        }),
                    });
                    *parent_child_count += 1;
                    let mut group_children = 0usize;
                    emit_children(
                        entity_id,
                        Some(&label),
                        &mut group_children,
                        page_ref,
                        page_w,
                        page_h,
                        legacy_dir,
                        source_role,
                        entity_map,
                        children_map,
                        relations_from,
                        balloon_flows,
                        created_balloons,
                        next_label_id,
                        ops,
                    );
                    continue;
                }

                // Cleanup / Paint raster layer
                if let Some(raster) =
                    decode_component::<RasterLayerComponent>(&entity.components, KIND_RASTER_LAYER)
                {
                    if let Some(assets) =
                        decode_component::<AssetsComponent>(&entity.components, KIND_ASSETS)
                    {
                        if let Some(asset) = assets.values.get(source_role) {
                            let path = blob_path(legacy_dir, asset.blob);
                            if let Ok(bytes) = fs_err::read(&path) {
                                if let Ok(img) = image::load_from_memory(&bytes) {
                                    let rgba = if img.width() != page_w || img.height() != page_h {
                                        img.resize_exact(
                                            page_w,
                                            page_h,
                                            image::imageops::FilterType::Triangle,
                                        )
                                        .into_rgba8()
                                    } else {
                                        img.into_rgba8()
                                    };
                                    let label =
                                        Ref::try_from(format!("$l{}", *next_label_id)).unwrap();
                                    *next_label_id += 1;
                                    let name = if raster.name.trim().is_empty() {
                                        match raster.kind {
                                            RasterLayerKind::Cleanup => "Cleanup".to_owned(),
                                            RasterLayerKind::Paint => "Paint".to_owned(),
                                        }
                                    } else {
                                        raster.name
                                    };
                                    ops.push(Op::AddLayer {
                                        id: Some(label.clone()),
                                        page: page_ref.clone(),
                                        parent: parent_ref.cloned(),
                                        index: *parent_child_count,
                                        layer: Box::new(NewLayer {
                                            name,
                                            visible,
                                            locked: false,
                                            opacity,
                                            blend: None,
                                            attributes: Attributes::new(),
                                            content: Content::Raster(Raster {
                                                offset: Offset { x: 0, y: 0 },
                                            }),
                                        }),
                                    });
                                    *parent_child_count += 1;
                                    ops.push(Op::WritePixels {
                                        layer: label,
                                        rect: Rect {
                                            x: 0,
                                            y: 0,
                                            width: page_w,
                                            height: page_h,
                                        },
                                        pixels: rgba.into_raw(),
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }

                // Text / Block layer
                if let Some(text_layout) =
                    decode_component::<TextLayoutComponent>(&entity.components, KIND_TEXT_LAYER)
                {
                    let Some(content_id) = relations_from
                        .get(&(entity_id, REL_PRESENTS))
                        .and_then(|targets| targets.first().copied())
                    else {
                        continue;
                    };
                    let content_entity = entity_map.get(&content_id);
                    let source_comp = content_entity.and_then(|e| {
                        decode_component::<SourceTextComponent>(&e.components, KIND_TEXT_SOURCE)
                    });
                    let translation_comp = content_entity.and_then(|e| {
                        decode_component::<TranslationComponent>(
                            &e.components,
                            KIND_TEXT_TRANSLATION,
                        )
                    });
                    let source_str = source_comp
                        .as_ref()
                        .map(|s| s.text.value.clone())
                        .unwrap_or_default();
                    let translation_str = translation_comp
                        .as_ref()
                        .map(|t| t.text.value.clone())
                        .unwrap_or_default();
                    if source_str.trim().is_empty() && translation_str.trim().is_empty() {
                        continue;
                    }

                    let authored_geom =
                        decode_component::<GeometryComponent>(&entity.components, KIND_GEOMETRY);
                    let flow_balloon_id = relations_from
                        .get(&(entity_id, REL_FLOWS_IN))
                        .and_then(|v| v.first().copied());
                    let recognized_region = relations_from
                        .get(&(content_id, REL_RECOGNIZED_FROM))
                        .and_then(|v| v.first().copied())
                        .and_then(|id| entity_map.get(&id));
                    let ocr = recognized_region.and_then(|e| {
                        decode_component::<OcrAnalysisComponent>(&e.components, KIND_ANALYSIS_OCR)
                    });

                    let placement = if let Some(p) = balloon_flows.get(&entity_id) {
                        Some(p.clone())
                    } else if let Some(balloon_id) = flow_balloon_id {
                        entity_map
                            .get(&balloon_id)
                            .and_then(|e| {
                                decode_component::<GeometryComponent>(&e.components, KIND_GEOMETRY)
                            })
                            .and_then(|geom| {
                                let pts = geometry_points(&geom);
                                bubble::geometry_frame(&pts, None).map(|frame| ResolvedPlacement {
                                    frame,
                                    page_polygon: (pts.len() >= 3).then_some(pts),
                                    balloon_entity: Some(balloon_id),
                                })
                            })
                    } else if let Some(geom) = relations_from
                        .get(&(entity_id, REL_FITS_TO))
                        .and_then(|v| v.first().copied())
                        .and_then(|id| entity_map.get(&id))
                        .and_then(|e| {
                            decode_component::<GeometryComponent>(&e.components, KIND_GEOMETRY)
                        })
                    {
                        let pts = geometry_points(&geom);
                        bubble::geometry_frame(&pts, None).map(|frame| ResolvedPlacement {
                            frame,
                            page_polygon: None,
                            balloon_entity: None,
                        })
                    } else if let Some(geom) = recognized_region.and_then(|e| {
                        decode_component::<GeometryComponent>(&e.components, KIND_GEOMETRY)
                    }) {
                        let pts = geometry_points(&geom);
                        bubble::geometry_frame(&pts, None).map(|frame| ResolvedPlacement {
                            frame,
                            page_polygon: None,
                            balloon_entity: None,
                        })
                    } else {
                        None
                    };

                    let resolved = if let Some(geom) = authored_geom {
                        let pts = geometry_points(&geom);
                        bubble::geometry_frame(&pts, text_layout.angle_degrees).map(|frame| {
                            let is_balloon = placement
                                .as_ref()
                                .and_then(|p| p.page_polygon.as_ref())
                                .is_some();
                            let page_polygon = is_balloon.then_some(pts).filter(|p| p.len() >= 3);
                            ResolvedPlacement {
                                frame,
                                page_polygon,
                                balloon_entity: placement.as_ref().and_then(|p| p.balloon_entity),
                            }
                        })
                    } else {
                        placement
                    };

                    let Some(resolved) = resolved else {
                        continue;
                    };

                    let bounds = Bounds {
                        x: f64::from(resolved.frame.bounds.x),
                        y: f64::from(resolved.frame.bounds.y),
                        width: f64::from(resolved.frame.bounds.width).max(1.0),
                        height: f64::from(resolved.frame.bounds.height).max(1.0),
                    };
                    let angle_rad = f64::from(resolved.frame.angle_degrees).to_radians();
                    let center = Point::new(
                        bounds.x + bounds.width * 0.5,
                        bounds.y + bounds.height * 0.5,
                    );
                    let turn = if resolved.frame.angle_degrees.abs() > 0.05 {
                        Affine::rotate_about(angle_rad, center)
                    } else {
                        Affine::IDENTITY
                    };

                    let typography =
                        decode_component::<TypographyComponent>(&entity.components, KIND_TYPOGRAPHY);
                    let auto_fit = typography.as_ref().map(|t| t.auto_fit).unwrap_or(true);

                    let build_frame = |is_translation: bool| -> (Frame, Projection) {
                        if is_translation {
                            if let Some(poly_pts) = &resolved.page_polygon {
                                if let Some(poly) = points_to_bezpath(poly_pts) {
                                    let local_poly = turn.inverse() * poly;
                                    if let Ok(scene_path) = ScenePath::try_from(local_poly.to_svg())
                                    {
                                        return (
                                            Frame::Path {
                                                path: scene_path,
                                                fit: if auto_fit {
                                                    PathFit::Best
                                                } else {
                                                    PathFit::None
                                                },
                                                anchor: Anchor::Center,
                                                inset: Frame::DEFAULT_INSET,
                                            },
                                            Projection::from(turn),
                                        );
                                    }
                                }
                            }
                        }
                        if matches!(text_layout.kind, TextLayoutKind::Point)
                            && resolved.page_polygon.is_none()
                        {
                            let translate = Affine::translate((bounds.x, bounds.y))
                                * Affine::rotate(angle_rad);
                            return (Frame::Point, Projection::from(translate));
                        }
                        (
                            Frame::Box {
                                bounds,
                                fit: if auto_fit { Fit::Best } else { Fit::None },
                                anchor: Anchor::Center,
                            },
                            Projection::from(turn),
                        )
                    };

                    let build_style = |is_translation: bool| -> TextStyle {
                        let chars = match &typography {
                            Some(t) => CharStyle {
                                family: t
                                    .preferred_font
                                    .clone()
                                    .filter(|s| !s.trim().is_empty()),
                                weight: t.font_weight,
                                italic: t.font_style.map(|s| {
                                    matches!(s, FontStyle::Italic | FontStyle::Oblique)
                                }),
                                size: t
                                    .size
                                    .map(f64::from)
                                    .filter(|&s| s.is_finite() && s > 0.0),
                                fill: t.color.map(rgba_from_u8),
                                stroke: t.stroke_color.map(rgba_from_u8),
                                stroke_width: t
                                    .stroke_width
                                    .map(f64::from)
                                    .filter(|&w| w.is_finite() && w >= 0.0),
                                orientation: None,
                                emphasis: None,
                                tracking: None,
                            },
                            None => CharStyle::default(),
                        };
                        let align = typography
                            .as_ref()
                            .and_then(|t| t.alignment)
                            .map(|a| match a {
                                TextAlignment::Start => Align::Start,
                                TextAlignment::Center => Align::Center,
                                TextAlignment::End => Align::End,
                                TextAlignment::Justify => Align::Justify,
                            })
                            .or_else(|| is_translation.then_some(Align::Center));
                        TextStyle {
                            chars,
                            align,
                            line_height: None,
                            kernel: is_translation.then_some(Kernel::Antique),
                        }
                    };

                    // Determine parent: nest inside a Balloon container when this text flows in a balloon.
                    let (target_parent_ref, target_index_is_balloon) =
                        if let Some(balloon_id) = resolved.balloon_entity {
                            if let Some((bref, bcount)) = created_balloons.get_mut(&balloon_id) {
                                let idx = *bcount;
                                *bcount += 1;
                                (Some((bref.clone(), idx)), true)
                            } else if let Some(outline_path) = entity_map
                                .get(&balloon_id)
                                .and_then(|e| {
                                    decode_component::<GeometryComponent>(
                                        &e.components,
                                        KIND_GEOMETRY,
                                    )
                                })
                                .and_then(|g| points_to_bezpath(&geometry_points(&g)))
                                .and_then(|bez| ScenePath::try_from(bez.to_svg()).ok())
                            {
                                let bref =
                                    Ref::try_from(format!("$l{}", *next_label_id)).unwrap();
                                *next_label_id += 1;
                                ops.push(Op::AddLayer {
                                    id: Some(bref.clone()),
                                    page: page_ref.clone(),
                                    parent: parent_ref.cloned(),
                                    index: *parent_child_count,
                                    layer: Box::new(NewLayer {
                                        name: String::new(),
                                        visible: true,
                                        locked: false,
                                        opacity: Opacity::OPAQUE,
                                        blend: None,
                                        attributes: Attributes::new(),
                                        content: Content::Balloon(Balloon {
                                            outline: outline_path,
                                        }),
                                    }),
                                });
                                *parent_child_count += 1;
                                created_balloons.insert(balloon_id, (bref.clone(), 1));
                                (Some((bref, 0)), true)
                            } else {
                                (None, false)
                            }
                        } else {
                            (None, false)
                        };

                    let content = if !source_str.trim().is_empty() {
                        // OCR + optional translation -> Block layer
                        let src_bounds = recognized_region
                            .and_then(|e| {
                                decode_component::<GeometryComponent>(&e.components, KIND_GEOMETRY)
                            })
                            .and_then(|g| bubble::geometry_bounds(&geometry_points(&g)))
                            .map(|b| Bounds {
                                x: f64::from(b.x),
                                y: f64::from(b.y),
                                width: f64::from(b.width).max(1.0),
                                height: f64::from(b.height).max(1.0),
                            })
                            .unwrap_or(bounds);
                        let src_dir = resolve_direction(&source_str, &src_bounds, None, ocr.as_ref());
                        let source_text = Text {
                            content: RichText::from(source_str.as_str()),
                            style: build_style(false),
                            frame: Frame::Box {
                                bounds: src_bounds,
                                fit: Fit::Shrink,
                                anchor: Anchor::Start,
                            },
                            direction: src_dir,
                            language: parse_lang(
                                source_comp
                                    .as_ref()
                                    .and_then(|s| s.language.as_ref().map(|l| l.0.as_str())),
                            ),
                            transform: Projection::default(),
                        };

                        let translation = if !translation_str.trim().is_empty() {
                            let (frame, transform) = build_frame(true);
                            let dir = resolve_direction(
                                &translation_str,
                                &bounds,
                                typography.as_ref(),
                                ocr.as_ref(),
                            );
                            Some(Text {
                                content: RichText::from(translation_str.as_str()),
                                style: build_style(true),
                                frame,
                                direction: dir,
                                language: parse_lang(
                                    translation_comp
                                        .as_ref()
                                        .and_then(|t| t.language.as_ref().map(|l| l.0.as_str())),
                                ),
                                transform,
                            })
                        } else {
                            None
                        };

                        Content::Block(Box::new(Block {
                            role: Role::Text,
                            source: source_text,
                            translation,
                            mask: empty_mask_part(),
                            cleanup: empty_cleanup_part(),
                        }))
                    } else {
                        // Standalone user-authored text layer
                        let (frame, transform) = build_frame(true);
                        let dir = resolve_direction(
                            &translation_str,
                            &bounds,
                            typography.as_ref(),
                            ocr.as_ref(),
                        );
                        Content::Text(Box::new(Text {
                            content: RichText::from(translation_str.as_str()),
                            style: build_style(true),
                            frame,
                            direction: dir,
                            language: parse_lang(
                                translation_comp
                                    .as_ref()
                                    .and_then(|t| t.language.as_ref().map(|l| l.0.as_str())),
                            ),
                            transform,
                        }))
                    };

                    let (actual_parent, actual_index) = match target_parent_ref {
                        Some((bref, idx)) if target_index_is_balloon => (Some(bref), idx),
                        _ => {
                            let idx = *parent_child_count;
                            *parent_child_count += 1;
                            (parent_ref.cloned(), idx)
                        }
                    };

                    ops.push(Op::AddLayer {
                        id: None,
                        page: page_ref.clone(),
                        parent: actual_parent,
                        index: actual_index,
                        layer: Box::new(NewLayer {
                            name: String::new(),
                            visible,
                            locked: false,
                            opacity,
                            blend: None,
                            attributes: Attributes::new(),
                            content,
                        }),
                    });
                    continue;
                }

                // Skip standalone analysis regions (already attached via relations above)
                if decode_component::<RegionComponent>(&entity.components, KIND_ANALYSIS_REGION)
                    .is_some()
                {
                    continue;
                }

                // Embedded image layer
                if let (Some(geom), Some(assets)) = (
                    decode_component::<GeometryComponent>(&entity.components, KIND_GEOMETRY),
                    decode_component::<AssetsComponent>(&entity.components, KIND_ASSETS),
                ) {
                    let pts = geometry_points(&geom);
                    if let (Some(frame), Some(asset)) = (
                        bubble::geometry_frame(&pts, None),
                        assets.values.get(source_role),
                    ) {
                        let path = blob_path(legacy_dir, asset.blob);
                        if let Ok(raw) = fs_err::read(&path) {
                            if let Ok((bytes, img_w, img_h)) = ensure_supported_image_bytes(raw) {
                                let hash = Hash::of(&bytes);
                                ops.push(Op::AddFile { bytes });
                                let sx = f64::from(frame.bounds.width) / f64::from(img_w);
                                let sy = f64::from(frame.bounds.height) / f64::from(img_h);
                                let affine = Affine::translate((
                                    f64::from(frame.bounds.x),
                                    f64::from(frame.bounds.y),
                                )) * Affine::scale_non_uniform(sx, sy);
                                ops.push(Op::AddLayer {
                                    id: None,
                                    page: page_ref.clone(),
                                    parent: parent_ref.cloned(),
                                    index: *parent_child_count,
                                    layer: Box::new(NewLayer {
                                        name: String::new(),
                                        visible,
                                        locked: false,
                                        opacity,
                                        blend: None,
                                        attributes: Attributes::new(),
                                        content: Content::Image(Image {
                                            file: hash,
                                            transform: Transform::from(affine),
                                        }),
                                    }),
                                });
                                *parent_child_count += 1;
                            }
                        }
                    }
                }
            }
        }

        emit_children(
            stored_page.id,
            None,
            &mut top_child_count,
            &page_ref,
            page_w,
            page_h,
            legacy_dir,
            &source_role,
            &entity_map,
            &children_map,
            &relations_from,
            &balloon_flows,
            &mut created_balloons,
            &mut next_label_id,
            &mut ops,
        );

        session
            .apply(Edit {
                label: format!("Import legacy page {}", page_index + 1),
                ops,
            })
            .with_context(|| format!("failed to import legacy page {}", page_index + 1))?;
    }

    session.clear_history()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::Library;

    fn make_png(rgba: [u8; 4], w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(w, h, image::Rgba(rgba));
        let mut bytes = Vec::new();
        PngEncoder::new(&mut bytes)
            .write_image(img.as_raw(), w, h, ExtendedColorType::Rgba8)
            .unwrap();
        bytes
    }

    fn encode_entry<T: SerializeRevisioned + Revisioned>(
        kind: &str,
        value: &T,
        blob_refs: Vec<BlobId>,
    ) -> StoredComponentEntry {
        StoredComponentEntry {
            key: ComponentKey {
                kind: kind.to_owned(),
            },
            value: StoredComponent {
                schema: u32::from(T::revision()),
                payload: revision::to_vec(value).unwrap(),
                record_refs: Vec::new(),
                blob_refs,
            },
        }
    }

    fn encode_state(state: &StoredStorageState) -> Vec<u8> {
        let body = revision::to_vec(state).unwrap();
        let checksum = blake3::hash(&body);
        let mut out = Vec::with_capacity(HEADER_BYTES + body.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(checksum.as_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn build_sample_khrproj(dir: &Path) {
        fs_err::create_dir_all(dir.join("blobs")).unwrap();
        let bg_bytes = make_png([255, 255, 255, 255], 120, 180);
        let bg_blob = BlobId(*blake3::hash(&bg_bytes).as_bytes());
        let bg_path = blob_path(dir, bg_blob);
        fs_err::create_dir_all(bg_path.parent().unwrap()).unwrap();
        fs_err::write(&bg_path, &bg_bytes).unwrap();

        let cleanup_bytes = make_png([240, 240, 240, 255], 120, 180);
        let cleanup_blob = BlobId(*blake3::hash(&cleanup_bytes).as_bytes());
        let cleanup_path = blob_path(dir, cleanup_blob);
        fs_err::create_dir_all(cleanup_path.parent().unwrap()).unwrap();
        fs_err::write(&cleanup_path, &cleanup_bytes).unwrap();

        let page_id = EntityId(Uuid::now_v7());
        let cleanup_id = EntityId(Uuid::now_v7());
        let balloon_id = EntityId(Uuid::now_v7());
        let text_layer_id = EntityId(Uuid::now_v7());
        let content_id = EntityId(Uuid::now_v7());

        let mut page_assets = BTreeMap::new();
        page_assets.insert(
            AssetRole("source".to_owned()),
            Asset {
                origin: Origin::User,
                blob: bg_blob,
                media_type: "image/png".to_owned(),
                metadata: AssetMetadata {
                    width: Some(120),
                    height: Some(180),
                    attributes: BTreeMap::new(),
                },
            },
        );
        let mut cleanup_assets = BTreeMap::new();
        cleanup_assets.insert(
            AssetRole("source".to_owned()),
            Asset {
                origin: Origin::User,
                blob: cleanup_blob,
                media_type: "image/png".to_owned(),
                metadata: AssetMetadata {
                    width: Some(120),
                    height: Some(180),
                    attributes: BTreeMap::new(),
                },
            },
        );

        let mut src_payload = Vec::new();
        Authored {
            value: "こんにちは".to_owned(),
            origin: Origin::User,
        }
        .serialize_revisioned(&mut src_payload)
        .unwrap();
        Some(LanguageTag("ja".to_owned()))
            .serialize_revisioned(&mut src_payload)
            .unwrap();

        let mut tr_payload = Vec::new();
        Authored {
            value: "Hello!".to_owned(),
            origin: Origin::User,
        }
        .serialize_revisioned(&mut tr_payload)
        .unwrap();
        Some(LanguageTag("en".to_owned()))
            .serialize_revisioned(&mut tr_payload)
            .unwrap();

        let scene = StoredSceneState {
            page_order_epoch: 1,
            project_components: Vec::new(),
            pages: vec![StoredPage {
                id: page_id,
                epoch: 1,
                entities: vec![
                    StoredEntity {
                        id: page_id,
                        parent: None,
                        components: vec![
                            encode_entry(KIND_ASSETS, &AssetsComponent { values: page_assets }, vec![bg_blob]),
                            encode_entry(
                                KIND_PAGE,
                                &PageComponent {
                                    label: "001.png".to_owned(),
                                    width: 120.0,
                                    height: 180.0,
                                },
                                Vec::new(),
                            ),
                        ],
                    },
                    StoredEntity {
                        id: cleanup_id,
                        parent: Some(page_id),
                        components: vec![
                            encode_entry(
                                KIND_RASTER_LAYER,
                                &RasterLayerComponent {
                                    origin: Origin::User,
                                    name: "Cleanup".to_owned(),
                                    kind: RasterLayerKind::Cleanup,
                                },
                                Vec::new(),
                            ),
                            encode_entry(
                                KIND_ASSETS,
                                &AssetsComponent { values: cleanup_assets },
                                vec![cleanup_blob],
                            ),
                        ],
                    },
                    StoredEntity {
                        id: balloon_id,
                        parent: Some(page_id),
                        components: vec![
                            encode_entry(
                                KIND_ANALYSIS_REGION,
                                &RegionComponent {
                                    origin: Origin::User,
                                    kind: RegionKind("balloon".to_owned()),
                                    label: None,
                                },
                                Vec::new(),
                            ),
                            encode_entry(
                                KIND_GEOMETRY,
                                &GeometryComponent {
                                    origin: Origin::User,
                                    points: vec![
                                        ScenePoint { x: 10.0, y: 10.0 },
                                        ScenePoint { x: 110.0, y: 10.0 },
                                        ScenePoint { x: 110.0, y: 90.0 },
                                        ScenePoint { x: 10.0, y: 90.0 },
                                    ],
                                },
                                Vec::new(),
                            ),
                        ],
                    },
                    StoredEntity {
                        id: text_layer_id,
                        parent: Some(page_id),
                        components: vec![encode_entry(
                            KIND_TEXT_LAYER,
                            &TextLayoutComponent {
                                origin: Origin::User,
                                kind: TextLayoutKind::Paragraph,
                                angle_degrees: None,
                            },
                            Vec::new(),
                        )],
                    },
                    StoredEntity {
                        id: content_id,
                        parent: Some(page_id),
                        components: vec![
                            StoredComponentEntry {
                                key: ComponentKey {
                                    kind: KIND_TEXT_SOURCE.to_owned(),
                                },
                                value: StoredComponent {
                                    schema: 1,
                                    payload: src_payload,
                                    record_refs: Vec::new(),
                                    blob_refs: Vec::new(),
                                },
                            },
                            StoredComponentEntry {
                                key: ComponentKey {
                                    kind: KIND_TEXT_TRANSLATION.to_owned(),
                                },
                                value: StoredComponent {
                                    schema: 1,
                                    payload: tr_payload,
                                    record_refs: Vec::new(),
                                    blob_refs: Vec::new(),
                                },
                            },
                        ],
                    },
                ],
            }],
            relations: vec![
                StoredRelation {
                    id: RelationId(Uuid::now_v7()),
                    value: Relation {
                        origin: Origin::User,
                        kind: RelationKind(REL_PRESENTS.to_owned()),
                        source: text_layer_id,
                        target: content_id,
                    },
                    components: Vec::new(),
                },
                StoredRelation {
                    id: RelationId(Uuid::now_v7()),
                    value: Relation {
                        origin: Origin::User,
                        kind: RelationKind(REL_FLOWS_IN.to_owned()),
                        source: text_layer_id,
                        target: balloon_id,
                    },
                    components: Vec::new(),
                },
            ],
        };

        let mut blobs = vec![bg_blob, cleanup_blob];
        blobs.sort();
        blobs.dedup();
        let storage = StoredStorageState {
            document: DocumentId(Uuid::now_v7()),
            revision: LegacyRevision(1),
            blobs,
            payload: revision::to_vec(&scene).unwrap(),
        };
        fs_err::write(dir.join("state-a.khr"), encode_state(&storage)).unwrap();
    }

    #[test]
    fn migrates_legacy_khrproj_directory_into_khr_and_archives_backup() {
        let tmp = tempfile::tempdir().unwrap();
        let projects_root = tmp.path().join("projects");
        let legacy_dir = projects_root.join("Sample Manga.khrproj");
        build_sample_khrproj(&legacy_dir);

        let library = Library::new(projects_root.clone()).unwrap();
        let names = library.list().unwrap();
        assert_eq!(names, vec!["Sample Manga".to_owned()]);
        assert!(projects_root.join("Sample Manga.khr").is_file());
        assert!(!legacy_dir.exists());
        assert!(tmp.path().join("legacy-khrproj").join("Sample Manga.khrproj").is_dir());

        let session = library.open("Sample Manga").unwrap();
        assert!(session.history().steps.is_empty());
        let project = session.project();
        let pages: Vec<_> = project.pages().collect();
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].size, Size { width: 120, height: 180 });
        assert!(pages[0].background.is_some());
        // Cleanup raster + Balloon(Block)
        assert_eq!(pages[0].layers.len(), 2);
        assert!(matches!(pages[0].layers[0].content, Content::Raster(_)));
        let Content::Balloon(_) = &pages[0].layers[1].content else {
            panic!("expected balloon layer");
        };
        let Content::Block(block) = &pages[0].layers[1].children[0].content else {
            panic!("expected block child inside balloon");
        };
        assert_eq!(block.source.content.text(), "こんにちは");
        assert_eq!(
            block.translation.as_ref().unwrap().content.text(),
            "Hello!"
        );
    }

    #[test]
    fn sanitizes_unsafe_legacy_names_and_preserves_existing_khr() {
        let tmp = tempfile::tempdir().unwrap();
        let projects_root = tmp.path().join("projects");
        // Unsafe `?` character allowed on macOS but rejected by Library::path
        let unsafe_legacy = projects_root.join("Heroine Profile?13.khrproj");
        build_sample_khrproj(&unsafe_legacy);

        // Existing `.khr` must never be overwritten by a `.khrproj` with the same name
        let existing_legacy = projects_root.join("Existing.khrproj");
        build_sample_khrproj(&existing_legacy);
        let existing_khr = projects_root.join("Existing.khr");
        let _existing = Session::create(&existing_khr, Meta::default()).unwrap();
        drop(_existing);

        let library = Library::new(projects_root.clone()).unwrap();
        let mut names = library.list().unwrap();
        names.sort();
        assert_eq!(names, vec!["Existing".to_owned(), "Heroine Profile_13".to_owned()]);

        // The sanitized project opens cleanly
        let opened = library.open("Heroine Profile_13").unwrap();
        assert_eq!(opened.project().pages().count(), 1);

        // Existing project was NOT overwritten (still has 0 pages)
        let untouched = library.open("Existing").unwrap();
        assert_eq!(untouched.project().pages().count(), 0);
        // Existing legacy dir was NOT moved since we didn't convert it
        assert!(existing_legacy.is_dir());

        // External import picks a free name without altering source dir
        let external = tmp.path().join("external").join("Existing.khrproj");
        build_sample_khrproj(&external);
        let (imported_name, imported_session) = library.import_legacy_dir(&external).unwrap();
        assert_eq!(imported_name, "Existing (imported)");
        assert_eq!(imported_session.project().pages().count(), 1);
        assert!(external.is_dir());
    }
}
