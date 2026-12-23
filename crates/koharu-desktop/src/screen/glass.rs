//! Native window Liquid Glass backdrop, macOS system glass reading, and glass region types.
//!
//! On macOS 26+, installs an `NSGlassEffectView` in the window's content view
//! directly behind winit's metal-backed `WinitView` so translucent CEF regions
//! refract the desktop and windows behind Koharu. Falls back to
//! `NSVisualEffectView` on earlier macOS versions.

use serde::{Deserialize, Serialize};
use specta::Type;

/// How Liquid Glass is rendered across the window and floating overlays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GlassStyle {
    Off,
    #[default]
    System,
    Regular,
    Clear,
    Custom,
}

/// Current operating-system Liquid Glass / transparency preferences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Type)]
pub struct SystemGlass {
    /// Whether the OS "Reduce Transparency" accessibility setting is active.
    pub reduce_transparency: bool,
    /// macOS System Settings -> Appearance -> Liquid Glass tint amount (`0.0` = Clear, `1.0` = Tinted),
    /// when exposed by the OS.
    pub tint_amount: Option<f32>,
}

/// Resolved Liquid Glass rendering parameters shared between the native
/// behind-window backdrop and the wgpu over-canvas refraction pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedGlass {
    pub enabled: bool,
    /// Continuous frost/tint intensity in `0.0..=1.0` (`0.0` = ultra-clear, `1.0` = heavily tinted).
    pub tint: f32,
    /// Whether native macOS glass should select the Clear variant over Regular.
    pub native_clear: bool,
    /// Optional extra native tint alpha for high-tint Custom slider positions.
    pub custom_tint_alpha: f32,
}

impl GlassStyle {
    /// Resolves this style + custom slider value (`0.0..=1.0`) against current
    /// OS transparency settings.
    #[must_use]
    pub fn resolve(self, custom_tint: f32) -> ResolvedGlass {
        let clamped = if custom_tint.is_finite() {
            custom_tint.clamp(0.0, 1.0)
        } else {
            0.5
        };
        match self {
            Self::Off => ResolvedGlass {
                enabled: false,
                tint: 1.0,
                native_clear: false,
                custom_tint_alpha: 0.0,
            },
            Self::System => {
                let sys = system_glass();
                if sys.reduce_transparency {
                    return ResolvedGlass {
                        enabled: false,
                        tint: 1.0,
                        native_clear: false,
                        custom_tint_alpha: 0.0,
                    };
                }
                let tint = sys.tint_amount.unwrap_or(0.5).clamp(0.0, 1.0);
                ResolvedGlass {
                    enabled: true,
                    tint,
                    native_clear: tint < 0.25,
                    custom_tint_alpha: 0.0,
                }
            }
            Self::Regular => ResolvedGlass {
                enabled: true,
                tint: 0.58,
                native_clear: false,
                custom_tint_alpha: 0.0,
            },
            Self::Clear => ResolvedGlass {
                enabled: true,
                tint: 0.20,
                native_clear: true,
                custom_tint_alpha: 0.0,
            },
            Self::Custom => ResolvedGlass {
                enabled: true,
                tint: clamped,
                native_clear: clamped < 0.35,
                custom_tint_alpha: if clamped > 0.65 {
                    ((clamped - 0.65) / 0.35) * 0.32
                } else {
                    0.0
                },
            },
        }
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

/// Reads current OS Liquid Glass / Reduce Transparency preferences.
#[cfg(target_os = "macos")]
#[must_use]
pub fn system_glass() -> SystemGlass {
    use objc2_app_kit::NSWorkspace;
    use objc2_foundation::{NSUserDefaults, ns_string};

    let reduce_transparency =
        NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceTransparency();
    let defaults = NSUserDefaults::standardUserDefaults();
    let key = ns_string!("NSGlassTintAmount");
    let tint_amount = defaults.objectForKey(key).map(|_| {
        let value = defaults.floatForKey(key);
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.5
        }
    });
    SystemGlass {
        reduce_transparency,
        tint_amount,
    }
}

#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn system_glass() -> SystemGlass {
    SystemGlass::default()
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

    use super::ResolvedGlass;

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

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct AppliedState {
        enabled: bool,
        native_clear: bool,
        tint_alpha_bucket: u8,
        dark: bool,
    }

    #[derive(Default)]
    pub struct WindowBackdrop {
        view: Option<BackingView>,
        applied: AppliedState,
    }

    impl WindowBackdrop {
        /// Applies `resolved` glass state to `window` on the AppKit main thread.
        pub fn apply(&mut self, window: &dyn Window, resolved: ResolvedGlass, dark: bool) {
            let next = AppliedState {
                enabled: resolved.enabled,
                native_clear: resolved.native_clear,
                tint_alpha_bucket: (resolved.custom_tint_alpha.clamp(0.0, 1.0) * 100.0).round()
                    as u8,
                dark,
            };
            if self.applied == next && (!resolved.enabled || self.view.is_some()) {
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

                if !resolved.enabled {
                    if let Some(installed) = self.view.take() {
                        installed.remove();
                    }
                    ns_window.setOpaque(true);
                    ns_window.setBackgroundColor(Some(&NSColor::windowBackgroundColor()));
                    self.applied = next;
                    return;
                }

                ns_window.setOpaque(false);
                ns_window.setBackgroundColor(Some(&NSColor::clearColor()));
                ns_window.setHasShadow(true);

                let resize_mask = NSAutoresizingMaskOptions::ViewWidthSizable
                    | NSAutoresizingMaskOptions::ViewHeightSizable;

                match &self.view {
                    Some(BackingView::Glass(glass)) => {
                        configure_glass(glass, resolved, dark);
                    }
                    Some(BackingView::VisualEffect(effect)) => {
                        configure_visual_effect(effect, resolved);
                    }
                    None => {
                        if available!(macos = 26.0) {
                            let glass = NSGlassEffectView::new(mtm);
                            glass.setFrame(content_view.bounds());
                            glass.setAutoresizingMask(resize_mask);
                            configure_glass(&glass, resolved, dark);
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
                            configure_visual_effect(&effect, resolved);
                            content_view.addSubview_positioned_relativeTo(
                                &effect,
                                NSWindowOrderingMode::Below,
                                Some(winit_view),
                            );
                            self.view = Some(BackingView::VisualEffect(effect));
                        }
                    }
                }
                self.applied = next;
            }
        }

        pub fn clear(&mut self) {
            if let Some(installed) = self.view.take() {
                installed.remove();
            }
            self.applied = AppliedState::default();
        }
    }

    fn configure_glass(glass: &NSGlassEffectView, resolved: ResolvedGlass, dark: bool) {
        let native_style = if resolved.native_clear {
            NSGlassEffectViewStyle::Clear
        } else {
            NSGlassEffectViewStyle::Regular
        };
        glass.setStyle(native_style);
        // Full-window backing lets NSWindow's native corner mask shape the outer
        // corners in windowed mode and go edge-to-edge in fullscreen without gaps.
        glass.setCornerRadius(0.0);
        if resolved.custom_tint_alpha > 0.005 {
            let base = if dark {
                NSColor::blackColor()
            } else {
                NSColor::whiteColor()
            };
            let tint = base.colorWithAlphaComponent(f64::from(resolved.custom_tint_alpha));
            glass.setTintColor(Some(&tint));
        } else {
            glass.setTintColor(None);
        }
    }

    fn configure_visual_effect(effect: &NSVisualEffectView, resolved: ResolvedGlass) {
        let material = if resolved.native_clear {
            NSVisualEffectMaterial::UnderWindowBackground
        } else {
            NSVisualEffectMaterial::HUDWindow
        };
        effect.setMaterial(material);
    }
}

#[cfg(not(target_os = "macos"))]
mod fallback {
    use winit::window::Window;

    use super::ResolvedGlass;

    #[derive(Default)]
    pub struct WindowBackdrop;

    impl WindowBackdrop {
        pub fn apply(&mut self, _window: &dyn Window, _resolved: ResolvedGlass, _dark: bool) {}
        pub fn clear(&mut self) {}
    }
}

#[cfg(not(target_os = "macos"))]
pub use fallback::WindowBackdrop;
#[cfg(target_os = "macos")]
pub use macos::WindowBackdrop;
