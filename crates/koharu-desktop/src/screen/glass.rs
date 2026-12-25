//! Native macOS 26 / 27 Liquid Glass host, accessibility observation, and glass region types.
//!
//! Strictly follows Apple's official AppKit Liquid Glass APIs (`NSGlassEffectView`,
//! `NSGlassEffectContainerView`, macOS 27.0+ `effectIsInteractive` & `effectiveCornerRadii`,
//! and `NSWorkspace` accessibility display preferences):
//!
//! Inside `NSWindow.contentView`:
//! - Layer 0 (bottom): `WinitView` hosting the opaque canvas/window `CAMetalLayer`
//!   (retains all winit pointer, keyboard, IME, cursor, and drag-and-drop handling).
//! - Layer 1 (middle): pass-through `NativeGlassHost` hosting two batched
//!   `NSGlassEffectContainerView` layers (`Chrome` below `Overlay`) with pooled sibling
//!   `NSGlassEffectView` instances per functional navigation/control region.
//! - Layer 2 (top): pass-through `NativeUiOverlayView` hosting the transparent CEF UI
//!   `CAMetalLayer` so crisp UI text and icons composite above the native Liquid Glass.

use serde::{Deserialize, Serialize};
use specta::Type;

/// Official Liquid Glass appearance variant matching `NSGlassEffectViewStyle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassStyle {
    /// Disables Liquid Glass and renders standard opaque window chrome.
    Off,
    /// Standard adaptive Liquid Glass (`NSGlassEffectViewStyleRegular`).
    /// Natively obeys macOS System Settings Liquid Glass and Accessibility preferences.
    #[default]
    Regular,
    /// Clear Liquid Glass (`NSGlassEffectViewStyleClear`) for floating controls
    /// over visually rich canvas artwork.
    Clear,
}

impl GlassStyle {
    #[must_use]
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Which OS appearance the window chrome and native glass should adopt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassAppearance {
    #[default]
    System,
    Light,
    Dark,
}

/// Visual tone for the opaque window backing layer beneath native glass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassTone {
    #[default]
    Light,
    Dark,
    Oled,
}

impl GlassTone {
    /// sRGB clear color for Layer 0 (matching the non-sRGB swapchain format).
    #[must_use]
    pub fn clear_color(self) -> wgpu::Color {
        match self {
            Self::Light => wgpu::Color {
                r: 239.0 / 255.0,
                g: 239.0 / 255.0,
                b: 242.0 / 255.0,
                a: 1.0,
            },
            Self::Dark => wgpu::Color {
                r: 22.0 / 255.0,
                g: 22.0 / 255.0,
                b: 24.0 / 255.0,
                a: 1.0,
            },
            Self::Oled => wgpu::Color::BLACK,
        }
    }
}

/// Z-layer & batching container for a native `NSGlassEffectView` region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassLayer {
    /// Base workspace navigation chrome (floating sidebars, inspector, toolbars,
    /// context bars, reader pill, floating HUDs). Batched in the primary
    /// `NSGlassEffectContainerView`.
    #[default]
    Chrome,
    /// Transient elevated overlays (popovers, menus, selects, dialogs, toasts).
    /// Batched in a separate `NSGlassEffectContainerView` above `Chrome` so they
    /// never merge into underlying toolbars or sidebars.
    Overlay,
}

/// A native Liquid Glass region in window CSS pixels (DIPs).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Type)]
pub struct GlassRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub radius: f32,
    pub layer: GlassLayer,
    /// Enables macOS 27.0+ `NSGlassEffectView.effectIsInteractive` visual response
    /// for interactive controls (floating toolbars, context bars, reader pills).
    pub interactive: bool,
    /// Forces `NSGlassEffectViewStyleRegular` even when the user selects `Clear`
    /// (per Apple HIG: `Clear` applies to floating controls over rich media/canvas,
    /// while structural sidebars & inspectors remain `Regular`).
    pub force_regular: bool,
}

/// Current operating-system Liquid Glass capabilities, accessibility preferences,
/// and outer window geometry reported through public AppKit APIs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Type)]
pub struct SystemGlass {
    /// Whether macOS 26.0+ native `NSGlassEffectView` is available.
    pub native_glass: bool,
    /// Whether macOS 27.0+ `NSGlassEffectView.effectIsInteractive` is available.
    pub interactive_glass: bool,
    /// Public `NSWorkspace.accessibilityDisplayShouldReduceTransparency`.
    pub reduce_transparency: bool,
    /// Public `NSWorkspace.accessibilityDisplayShouldIncreaseContrast`.
    pub increase_contrast: bool,
    /// Native outer window corner radius in points (`NSView.effectiveCornerRadii`
    /// on macOS 27.0+, `16.0` windowed / `0.0` fullscreen on macOS 26.x).
    pub window_corner_radius: f32,
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ptr::NonNull;

    use block2::RcBlock;
    use objc2::{
        MainThreadMarker, MainThreadOnly, available, define_class, msg_send, rc::Retained,
        runtime::AnyObject, sel,
    };
    use objc2_app_kit::{
        NSAutoresizingMaskOptions, NSColor, NSGlassEffectContainerView, NSGlassEffectView,
        NSGlassEffectViewStyle, NSResponder, NSView, NSWindowOrderingMode, NSWorkspace,
        NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification,
    };
    use objc2_foundation::{
        NSNotification, NSObject, NSObjectProtocol, NSOperationQueue, NSPoint, NSRect, NSSize,
    };
    use wgpu::rwh::{AppKitWindowHandle, HasWindowHandle as _, RawWindowHandle};
    use winit::window::Window;

    use super::{GlassLayer, GlassRegion, GlassStyle, GlassTone, SystemGlass};

    const MAX_REGIONS_PER_LAYER: usize = 32;

    define_class!(
        /// Flipped, non-opaque, hit-test-transparent `NSView` so every pointer,
        /// drag, scroll, hover, and IME event routes directly to `WinitView`.
        #[unsafe(super(NSView, NSResponder, NSObject))]
        #[thread_kind = MainThreadOnly]
        #[name = "KoharuPassThroughView"]
        struct PassThroughView;

        impl PassThroughView {
            #[unsafe(method(isFlipped))]
            fn is_flipped(&self) -> bool {
                true
            }

            #[unsafe(method(isOpaque))]
            fn is_opaque(&self) -> bool {
                false
            }

            #[unsafe(method(hitTest:))]
            fn hit_test(&self, _point: NSPoint) -> *mut NSView {
                std::ptr::null_mut()
            }
        }
    );

    impl PassThroughView {
        fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
            let alloc = mtm.alloc::<Self>();
            // SAFETY: `NSView -initWithFrame:` is the designated initializer.
            unsafe { msg_send![alloc, initWithFrame: frame] }
        }
    }

    /// Reads current OS Liquid Glass capabilities and public `NSWorkspace`
    /// accessibility preferences, optionally querying `window` for its live
    /// outer corner radius (`effectiveCornerRadii` on macOS 27.0+).
    #[must_use]
    pub fn system_glass(window: Option<&dyn Window>) -> SystemGlass {
        let native_glass = available!(macos = 26.0);
        let interactive_glass = available!(macos = 27.0);
        let workspace = NSWorkspace::sharedWorkspace();
        let reduce_transparency = workspace.accessibilityDisplayShouldReduceTransparency();
        let increase_contrast = workspace.accessibilityDisplayShouldIncreaseContrast();
        let window_corner_radius = window
            .and_then(read_window_corner_radius)
            .unwrap_or(if native_glass { 16.0 } else { 0.0 });
        SystemGlass {
            native_glass,
            interactive_glass,
            reduce_transparency,
            increase_contrast,
            window_corner_radius,
        }
    }

    fn read_window_corner_radius(window: &dyn Window) -> Option<f32> {
        if window.fullscreen().is_some() {
            return Some(0.0);
        }
        if !available!(macos = 26.0) {
            return Some(0.0);
        }
        let handle = window.window_handle().ok()?;
        let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
            return None;
        };
        let _mtm = MainThreadMarker::new()?;
        // SAFETY: runs on the AppKit main thread while `window` is alive.
        unsafe {
            let winit_view = &*(appkit.ns_view.as_ptr() as *const NSView);
            let ns_window = winit_view.window()?;
            let content_view = ns_window.contentView()?;
            if available!(macos = 27.0)
                && content_view.respondsToSelector(sel!(effectiveCornerRadii))
            {
                let radii: Option<Retained<AnyObject>> =
                    msg_send![&content_view, effectiveCornerRadii];
                if let Some(radii) = radii {
                    let top_left: f64 = msg_send![&*radii, topLeft];
                    if top_left.is_finite() && top_left >= 0.0 {
                        return Some(top_left as f32);
                    }
                }
            }
            Some(16.0)
        }
    }

    /// Registers a process-wide observer for `NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification`
    /// on the AppKit main queue, invoking `on_change` whenever Reduce Transparency
    /// or Increase Contrast changes in macOS System Settings.
    pub fn observe_accessibility(on_change: impl Fn() + 'static) {
        let center = NSWorkspace::sharedWorkspace().notificationCenter();
        let queue = NSOperationQueue::mainQueue();
        let block = RcBlock::new(move |_notification: NonNull<NSNotification>| {
            on_change();
        });
        // SAFETY: observer lives for the process lifetime and runs on the main queue.
        let observer = unsafe {
            center.addObserverForName_object_queue_usingBlock(
                Some(NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification),
                None,
                Some(&queue),
                &block,
            )
        };
        // Keep the notification token alive for the lifetime of the app.
        std::mem::forget(observer);
    }

    struct GlassLayerContainer {
        container: Retained<NSGlassEffectContainerView>,
        content: Retained<PassThroughView>,
        pool: Vec<Retained<NSGlassEffectView>>,
    }

    impl GlassLayerContainer {
        fn new(mtm: MainThreadMarker, bounds: NSRect) -> Self {
            let resize_mask = NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable;
            let container = NSGlassEffectContainerView::initWithFrame(mtm.alloc(), bounds);
            container.setAutoresizingMask(resize_mask);
            // Spacing 0 batches sibling glass views in one pass without distorting
            // or merging adjacent non-overlapping surfaces.
            container.setSpacing(0.0);

            let content = PassThroughView::new(mtm, bounds);
            content.setAutoresizingMask(resize_mask);
            container.setContentView(Some(&content));

            Self {
                container,
                content,
                pool: Vec::new(),
            }
        }

        fn sync(
            &mut self,
            mtm: MainThreadMarker,
            style: GlassStyle,
            regions: impl Iterator<Item = GlassRegion>,
        ) {
            let mut active = 0usize;
            for region in regions.take(MAX_REGIONS_PER_LAYER) {
                if !region.x.is_finite()
                    || !region.y.is_finite()
                    || !region.width.is_finite()
                    || !region.height.is_finite()
                    || region.width < 2.0
                    || region.height < 2.0
                {
                    continue;
                }
                if active >= self.pool.len() {
                    let glass = NSGlassEffectView::new(mtm);
                    let inner = PassThroughView::new(mtm, glass.bounds());
                    inner.setAutoresizingMask(
                        NSAutoresizingMaskOptions::ViewWidthSizable
                            | NSAutoresizingMaskOptions::ViewHeightSizable,
                    );
                    // Official `NSGlassEffectView` invariant: always embed content via
                    // `contentView` rather than adding arbitrary direct subviews.
                    glass.setContentView(Some(&inner));
                    self.content.addSubview(&glass);
                    self.pool.push(glass);
                }

                let glass = &self.pool[active];
                let frame = NSRect::new(
                    NSPoint::new(f64::from(region.x), f64::from(region.y)),
                    NSSize::new(f64::from(region.width), f64::from(region.height)),
                );
                let max_radius = (region.width.min(region.height) * 0.5).max(0.0);
                let radius = if region.radius.is_finite() {
                    region.radius.clamp(0.0, max_radius)
                } else {
                    0.0
                };
                let native_style = if region.force_regular || style == GlassStyle::Regular {
                    NSGlassEffectViewStyle::Regular
                } else {
                    NSGlassEffectViewStyle::Clear
                };

                glass.setHidden(false);
                glass.setFrame(frame);
                glass.setCornerRadius(f64::from(radius));
                glass.setStyle(native_style);
                // Keep tintColor unset so macOS natively adapts to Light/Dark,
                // System Settings Liquid Glass preference, and Accessibility modes.
                glass.setTintColor(None);
                set_effect_interactive(glass, region.interactive);
                active += 1;
            }
            for glass in &self.pool[active..] {
                glass.setHidden(true);
            }
        }

        fn hide_all(&self) {
            for glass in &self.pool {
                glass.setHidden(true);
            }
        }
    }

    fn set_effect_interactive(glass: &NSGlassEffectView, interactive: bool) {
        if available!(macos = 27.0) && glass.respondsToSelector(sel!(setEffectIsInteractive:)) {
            // SAFETY: `-[NSGlassEffectView setEffectIsInteractive:(BOOL)]` is a public
            // macOS 27.0+ AppKit property verified via runtime availability and selector check.
            unsafe {
                let _: () = msg_send![glass, setEffectIsInteractive: interactive];
            }
        }
    }

    struct InstalledLayers {
        glass_host: Retained<PassThroughView>,
        chrome: GlassLayerContainer,
        overlay: GlassLayerContainer,
        ui_overlay_view: Retained<PassThroughView>,
    }

    impl InstalledLayers {
        fn remove(self) {
            self.ui_overlay_view.removeFromSuperview();
            self.glass_host.removeFromSuperview();
        }
    }

    /// Manages the native macOS 26/27 3-layer AppKit Liquid Glass hierarchy
    /// (`WinitView` < `NSGlassEffectContainerView`s < `UiOverlayView`).
    #[derive(Default)]
    pub struct NativeGlassHost {
        installed: Option<InstalledLayers>,
        applied_style: Option<GlassStyle>,
        applied_tone: Option<GlassTone>,
        applied_chrome_regions: Vec<GlassRegion>,
        applied_overlay_regions: Vec<GlassRegion>,
    }

    impl NativeGlassHost {
        /// Ensures Layer 1 (`NSGlassEffectContainerView`s) and Layer 2 (`UiOverlayView`)
        /// are installed in `window`'s `contentView` on macOS 26+, returning Layer 2's
        /// `RawWindowHandle` so `Compositor` can attach its transparent UI `CAMetalLayer`.
        pub fn ensure_installed(&mut self, window: &dyn Window) -> Option<RawWindowHandle> {
            if !available!(macos = 26.0) {
                return None;
            }
            if let Some(installed) = &self.installed {
                return Some(appkit_handle(&installed.ui_overlay_view));
            }
            let handle = window.window_handle().ok()?;
            let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
                return None;
            };
            let mtm = MainThreadMarker::new()?;

            // SAFETY: runs on the AppKit main thread while `window` and its
            // winit content view are alive.
            unsafe {
                let winit_view = &*(appkit.ns_view.as_ptr() as *const NSView);
                let ns_window = winit_view.window()?;
                let content_view = ns_window.contentView()?;
                let bounds = content_view.bounds();
                let resize_mask = NSAutoresizingMaskOptions::ViewWidthSizable
                    | NSAutoresizingMaskOptions::ViewHeightSizable;

                let glass_host = PassThroughView::new(mtm, bounds);
                glass_host.setAutoresizingMask(resize_mask);
                glass_host.setHidden(true);

                let chrome = GlassLayerContainer::new(mtm, bounds);
                let overlay = GlassLayerContainer::new(mtm, bounds);
                glass_host.addSubview(&chrome.container);
                glass_host.addSubview_positioned_relativeTo(
                    &overlay.container,
                    NSWindowOrderingMode::Above,
                    Some(&chrome.container),
                );

                content_view.addSubview_positioned_relativeTo(
                    &glass_host,
                    NSWindowOrderingMode::Above,
                    Some(winit_view),
                );

                let ui_overlay_view = PassThroughView::new(mtm, bounds);
                ui_overlay_view.setAutoresizingMask(resize_mask);
                ui_overlay_view.setWantsLayer(true);
                ui_overlay_view.setHidden(true);
                content_view.addSubview_positioned_relativeTo(
                    &ui_overlay_view,
                    NSWindowOrderingMode::Above,
                    Some(&glass_host),
                );

                let overlay_handle = appkit_handle(&ui_overlay_view);
                self.installed = Some(InstalledLayers {
                    glass_host,
                    chrome,
                    overlay,
                    ui_overlay_view,
                });
                Some(overlay_handle)
            }
        }

        /// Returns the Layer 2 `RawWindowHandle` if installed.
        pub fn overlay_handle(&self) -> Option<RawWindowHandle> {
            self.installed
                .as_ref()
                .map(|installed| appkit_handle(&installed.ui_overlay_view))
        }

        /// Synchronizes window backing tone, layer visibility, and pooled native
        /// `NSGlassEffectView` regions. Returns `true` when 3-layer native Liquid Glass
        /// compositing is active.
        pub fn sync(
            &mut self,
            window: &dyn Window,
            style: GlassStyle,
            tone: GlassTone,
            regions: &[GlassRegion],
        ) -> bool {
            let active = available!(macos = 26.0) && style.is_enabled();
            let style_changed = self.applied_style != Some(style);
            let tone_changed = self.applied_tone != Some(tone);
            if !active {
                if !style_changed && !tone_changed {
                    return false;
                }
                if tone_changed {
                    apply_window_background(window, tone);
                }
                if let Some(installed) = &self.installed {
                    installed.chrome.hide_all();
                    installed.overlay.hide_all();
                    installed.glass_host.setHidden(true);
                    installed.ui_overlay_view.setHidden(true);
                }
                self.applied_style = Some(style);
                self.applied_tone = Some(tone);
                self.applied_chrome_regions.clear();
                self.applied_overlay_regions.clear();
                return false;
            }

            let chrome_changed = style_changed
                || self.installed.is_none()
                || !regions_eq(
                    &self.applied_chrome_regions,
                    regions
                        .iter()
                        .copied()
                        .filter(|region| region.layer == GlassLayer::Chrome),
                );
            let overlay_changed = style_changed
                || self.installed.is_none()
                || !regions_eq(
                    &self.applied_overlay_regions,
                    regions
                        .iter()
                        .copied()
                        .filter(|region| region.layer == GlassLayer::Overlay),
                );
            if !tone_changed && !chrome_changed && !overlay_changed {
                return true;
            }

            if tone_changed {
                apply_window_background(window, tone);
            }

            if self.ensure_installed(window).is_none() {
                return false;
            }
            let Some(mtm) = MainThreadMarker::new() else {
                return false;
            };
            if let Some(installed) = &mut self.installed {
                if style_changed {
                    installed.glass_host.setHidden(false);
                    installed.ui_overlay_view.setHidden(false);
                }
                if chrome_changed {
                    self.applied_chrome_regions.clear();
                    self.applied_chrome_regions.extend(
                        regions
                            .iter()
                            .copied()
                            .filter(|region| region.layer == GlassLayer::Chrome),
                    );
                    installed
                        .chrome
                        .sync(mtm, style, self.applied_chrome_regions.iter().copied());
                }
                if overlay_changed {
                    self.applied_overlay_regions.clear();
                    self.applied_overlay_regions.extend(
                        regions
                            .iter()
                            .copied()
                            .filter(|region| region.layer == GlassLayer::Overlay),
                    );
                    installed.overlay.sync(
                        mtm,
                        style,
                        self.applied_overlay_regions.iter().copied(),
                    );
                }
            }
            self.applied_style = Some(style);
            self.applied_tone = Some(tone);
            true
        }

        /// Removes installed AppKit glass & overlay views. Caller MUST drop
        /// `Compositor` first so the overlay `wgpu::Surface` releases its `CAMetalLayer`.
        pub fn clear(&mut self) {
            if let Some(installed) = self.installed.take() {
                installed.remove();
            }
            self.applied_style = None;
            self.applied_tone = None;
            self.applied_chrome_regions.clear();
            self.applied_overlay_regions.clear();
        }
    }

    fn regions_eq(current: &[GlassRegion], next: impl Iterator<Item = GlassRegion>) -> bool {
        let mut iter = next;
        for region in current {
            if iter.next().as_ref() != Some(region) {
                return false;
            }
        }
        iter.next().is_none()
    }

    fn appkit_handle(view: &PassThroughView) -> RawWindowHandle {
        let ptr = NonNull::from(view).cast();
        RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr))
    }

    fn apply_window_background(window: &dyn Window, tone: GlassTone) {
        let Ok(handle) = window.window_handle() else {
            return;
        };
        let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
            return;
        };
        if MainThreadMarker::new().is_none() {
            return;
        }
        // SAFETY: runs on the AppKit main thread while `window` is alive.
        unsafe {
            let winit_view = &*(appkit.ns_view.as_ptr() as *const NSView);
            let Some(ns_window) = winit_view.window() else {
                return;
            };
            let color = match tone {
                GlassTone::Light => NSColor::colorWithSRGBRed_green_blue_alpha(
                    239.0 / 255.0,
                    239.0 / 255.0,
                    242.0 / 255.0,
                    1.0,
                ),
                GlassTone::Dark => NSColor::colorWithSRGBRed_green_blue_alpha(
                    22.0 / 255.0,
                    22.0 / 255.0,
                    24.0 / 255.0,
                    1.0,
                ),
                GlassTone::Oled => NSColor::blackColor(),
            };
            // Keep NSWindow opaque with a tone-matched backing color so there are
            // zero transparent gaps between floating glass panels and zero resize flash.
            ns_window.setOpaque(true);
            ns_window.setBackgroundColor(Some(&color));
            ns_window.setHasShadow(true);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod fallback {
    use wgpu::rwh::RawWindowHandle;
    use winit::window::Window;

    use super::{GlassRegion, GlassStyle, GlassTone, SystemGlass};

    #[must_use]
    pub fn system_glass(_window: Option<&dyn Window>) -> SystemGlass {
        SystemGlass::default()
    }

    pub fn observe_accessibility(_on_change: impl Fn() + 'static) {}

    #[derive(Default)]
    pub struct NativeGlassHost;

    impl NativeGlassHost {
        pub fn ensure_installed(&mut self, _window: &dyn Window) -> Option<RawWindowHandle> {
            None
        }

        pub fn overlay_handle(&self) -> Option<RawWindowHandle> {
            None
        }

        pub fn sync(
            &mut self,
            _window: &dyn Window,
            _style: GlassStyle,
            _tone: GlassTone,
            _regions: &[GlassRegion],
        ) -> bool {
            false
        }

        pub fn clear(&mut self) {}
    }
}

#[cfg(not(target_os = "macos"))]
pub use fallback::{NativeGlassHost, observe_accessibility, system_glass};
#[cfg(target_os = "macos")]
pub use macos::{NativeGlassHost, observe_accessibility, system_glass};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_glass_style_is_official_regular() {
        assert_eq!(GlassStyle::default(), GlassStyle::Regular);
        assert!(GlassStyle::Regular.is_enabled());
        assert!(GlassStyle::Clear.is_enabled());
        assert!(!GlassStyle::Off.is_enabled());
    }
}
