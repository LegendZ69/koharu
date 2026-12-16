//! Native window Liquid Glass backdrop and glass region types.
//!
//! On macOS 26+, installs an `NSGlassEffectView` in the window's content view
//! directly behind winit's metal-backed `WinitView` so translucent CEF regions
//! refract the desktop and windows behind Koharu. Falls back to
//! `NSVisualEffectView` on earlier macOS versions.

use serde::Deserialize;
use specta::Type;

/// How Liquid Glass is rendered across the window and floating overlays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassStyle {
    #[default]
    Off,
    Regular,
    Clear,
}

impl GlassStyle {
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

/// A floating glass surface's rounded rectangle over the window, in CSS pixels.
///
/// Used by the wgpu compositor to blur and refract the GPU canvas underneath
/// CEF's semi-transparent floating panels, which Chromium's CSS
/// `backdrop-filter` cannot sample.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Type)]
pub struct GlassRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub radius: f32,
}

#[cfg(target_os = "macos")]
mod macos {
    use objc2::{MainThreadMarker, available, rc::Retained};
    use objc2_app_kit::{
        NSAutoresizingMaskOptions, NSColor, NSGlassEffectView, NSGlassEffectViewStyle, NSView,
        NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
        NSVisualEffectView, NSWindowOrderingMode,
    };
    use wgpu::rwh::{HasWindowHandle as _, RawWindowHandle};
    use winit::window::Window;

    use super::GlassStyle;

    enum BackingView {
        Glass(Retained<NSGlassEffectView>),
        VisualEffect(Retained<NSVisualEffectView>),
    }

    impl BackingView {
        fn remove(&self) {
            match self {
                Self::Glass(view) => view.removeFromSuperview(),
                Self::VisualEffect(view) => view.removeFromSuperview(),
            }
        }
    }

    #[derive(Default)]
    pub struct WindowBackdrop {
        view: Option<BackingView>,
        style: GlassStyle,
    }

    impl WindowBackdrop {
        /// Applies `style` to `window` on the AppKit main thread.
        pub fn apply(&mut self, window: &dyn Window, style: GlassStyle) {
            if self.style == style && (style == GlassStyle::Off || self.view.is_some()) {
                return;
            }
            let Ok(handle) = window.window_handle() else {
                return;
            };
            let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
                return;
            };
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };

            // SAFETY: runs on the AppKit main thread while `window` and its
            // winit content view are alive.
            unsafe {
                let winit_view = &*(appkit.ns_view.as_ptr() as *const NSView);
                let Some(ns_window) = winit_view.window() else {
                    return;
                };
                let Some(content_view) = ns_window.contentView() else {
                    return;
                };

                if style == GlassStyle::Off {
                    if let Some(installed) = self.view.take() {
                        installed.remove();
                    }
                    ns_window.setOpaque(true);
                    ns_window.setBackgroundColor(Some(&NSColor::windowBackgroundColor()));
                    self.style = GlassStyle::Off;
                    return;
                }

                ns_window.setOpaque(false);
                ns_window.setBackgroundColor(Some(&NSColor::clearColor()));
                ns_window.setHasShadow(true);

                let resize_mask = NSAutoresizingMaskOptions::ViewWidthSizable
                    | NSAutoresizingMaskOptions::ViewHeightSizable;

                match &self.view {
                    Some(BackingView::Glass(glass)) => {
                        configure_glass(glass, style);
                    }
                    Some(BackingView::VisualEffect(effect)) => {
                        configure_visual_effect(effect, style);
                    }
                    None => {
                        if available!(macos = 26.0) {
                            let glass = NSGlassEffectView::new(mtm);
                            glass.setFrame(content_view.bounds());
                            glass.setAutoresizingMask(resize_mask);
                            configure_glass(&glass, style);
                            content_view.addSubview_positioned_relativeTo(
                                &glass,
                                NSWindowOrderingMode::Below,
                                Some(winit_view),
                            );
                            self.view = Some(BackingView::Glass(glass));
                        } else {
                            let effect = NSVisualEffectView::new(mtm);
                            effect.setFrame(content_view.bounds());
                            effect.setAutoresizingMask(resize_mask);
                            effect.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
                            effect.setState(NSVisualEffectState::Active);
                            configure_visual_effect(&effect, style);
                            content_view.addSubview_positioned_relativeTo(
                                &effect,
                                NSWindowOrderingMode::Below,
                                Some(winit_view),
                            );
                            self.view = Some(BackingView::VisualEffect(effect));
                        }
                    }
                }
                self.style = style;
            }
        }

        pub fn clear(&mut self) {
            if let Some(installed) = self.view.take() {
                installed.remove();
            }
            self.style = GlassStyle::Off;
        }
    }

    fn configure_glass(glass: &NSGlassEffectView, style: GlassStyle) {
        let native_style = match style {
            GlassStyle::Clear => NSGlassEffectViewStyle::Clear,
            GlassStyle::Regular | GlassStyle::Off => NSGlassEffectViewStyle::Regular,
        };
        glass.setStyle(native_style);
        // Full-window backing lets NSWindow's native corner mask shape the outer
        // corners in windowed mode and go edge-to-edge in fullscreen without gaps.
        glass.setCornerRadius(0.0);
        glass.setTintColor(None);
    }

    fn configure_visual_effect(effect: &NSVisualEffectView, style: GlassStyle) {
        let material = match style {
            GlassStyle::Clear => NSVisualEffectMaterial::UnderWindowBackground,
            GlassStyle::Regular | GlassStyle::Off => NSVisualEffectMaterial::HUDWindow,
        };
        effect.setMaterial(material);
    }
}

#[cfg(not(target_os = "macos"))]
mod fallback {
    use winit::window::Window;

    use super::GlassStyle;

    #[derive(Default)]
    pub struct WindowBackdrop;

    impl WindowBackdrop {
        pub fn apply(&mut self, _window: &dyn Window, _style: GlassStyle) {}
        pub fn clear(&mut self) {}
    }
}

#[cfg(not(target_os = "macos"))]
pub use fallback::WindowBackdrop;
#[cfg(target_os = "macos")]
pub use macos::WindowBackdrop;
