//! Display HDR / Dolby Vision / Extended Dynamic Range (EDR) capability detection
//! and live Metal `CAMetalLayer` EDR configuration.
//!
//! On macOS, queries the window's active `NSScreen` for EDR headroom
//! (`maximumPotentialExtendedDynamicRangeColorComponentValue`,
//! `maximumExtendedDynamicRangeColorComponentValue`), Display P3 wide color gamut
//! (`canRepresentDisplayGamut:`), and `+[AVPlayer eligibleForHDRPlayback]` for
//! Dolby Vision / BT.2100 PQ HDR eligibility.

use serde::Serialize;
use specta::Type;

/// Live display HDR / Dolby Vision / EDR capability and window output state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Type)]
pub struct DisplayHdrInfo {
    /// Whether the active display supports HDR / Extended Dynamic Range (EDR).
    pub hdr_supported: bool,
    /// Whether the active display & OS pipeline support Dolby Vision / BT.2100 HDR.
    pub dolby_vision_supported: bool,
    /// Whether the display supports wide color gamut (Display P3 / Rec. 2020).
    pub wide_gamut_supported: bool,
    /// Current dynamic EDR headroom multiplier (`1.0` for SDR, `> 1.0` for HDR/EDR).
    pub current_edr_headroom: f32,
    /// Maximum potential EDR headroom multiplier reported by display hardware.
    pub max_potential_edr_headroom: f32,
    /// Whether the user enabled HDR / Dolby Vision output.
    pub enabled: bool,
    /// Whether the window surface is actively presenting in 16-bit HDR/EDR mode.
    pub active: bool,
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{ffi::c_void, sync::OnceLock};

    use block2::RcBlock;
    use core_foundation::base::{CFRelease, TCFType as _};
    use core_foundation::string::{CFString, CFStringRef};
    use objc2::{
        MainThreadMarker, msg_send,
        rc::Retained,
        runtime::{AnyClass, AnyObject},
        sel,
    };
    use objc2_app_kit::{
        NSApplicationDidChangeScreenParametersNotification, NSDisplayGamut, NSScreen, NSView,
    };
    use objc2_foundation::{NSNotification, NSNotificationCenter, NSOperationQueue};
    use wgpu::rwh::{HasWindowHandle as _, RawWindowHandle};
    use winit::window::Window;

    use super::DisplayHdrInfo;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateWithName(name: CFStringRef) -> *mut c_void;
    }

    /// Queries `+[AVPlayer eligibleForHDRPlayback]` dynamically so Koharu doesn't
    /// hard-link AVFoundation while still getting Apple's authoritative macOS
    /// HDR10 / HLG / Dolby Vision hardware eligibility check.
    fn avplayer_eligible_for_hdr() -> Option<bool> {
        static LOADED: OnceLock<()> = OnceLock::new();
        LOADED.get_or_init(|| unsafe {
            let path = c"/System/Library/Frameworks/AVFoundation.framework/AVFoundation";
            libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        });
        let cls = AnyClass::get(c"AVPlayer")?;
        // SAFETY: `eligibleForHDRPlayback` is a public class property on AVPlayer (macOS 10.15+).
        unsafe {
            let responds: bool = msg_send![cls, respondsToSelector: sel!(eligibleForHDRPlayback)];
            if !responds {
                return None;
            }
            let eligible: bool = msg_send![cls, eligibleForHDRPlayback];
            Some(eligible)
        }
    }

    fn screen_for(
        window: Option<&dyn Window>,
        mtm: MainThreadMarker,
    ) -> Option<Retained<NSScreen>> {
        if let Some(window) = window
            && let Ok(handle) = window.window_handle()
            && let RawWindowHandle::AppKit(appkit) = handle.as_raw()
        {
            // SAFETY: runs on the AppKit main thread while `window` is alive.
            unsafe {
                let view = &*(appkit.ns_view.as_ptr() as *const NSView);
                if let Some(ns_window) = view.window()
                    && let Some(screen) = ns_window.screen()
                {
                    return Some(screen);
                }
            }
        }
        NSScreen::mainScreen(mtm)
    }

    #[must_use]
    pub fn detect(window: Option<&dyn Window>, enabled: bool, active: bool) -> DisplayHdrInfo {
        let Some(mtm) = MainThreadMarker::new() else {
            return DisplayHdrInfo {
                enabled,
                active: false,
                ..DisplayHdrInfo::default()
            };
        };
        let Some(screen) = screen_for(window, mtm) else {
            return DisplayHdrInfo {
                enabled,
                active: false,
                ..DisplayHdrInfo::default()
            };
        };
        let current = screen.maximumExtendedDynamicRangeColorComponentValue() as f32;
        let potential = screen.maximumPotentialExtendedDynamicRangeColorComponentValue() as f32;
        let wide_gamut = screen.canRepresentDisplayGamut(NSDisplayGamut::P3);
        let current_edr_headroom = if current.is_finite() && current >= 1.0 {
            current
        } else {
            1.0
        };
        let max_potential_edr_headroom = if potential.is_finite() && potential >= 1.0 {
            potential
        } else {
            1.0
        };
        let hdr_supported = max_potential_edr_headroom > 1.01;
        let av_hdr = avplayer_eligible_for_hdr().unwrap_or(false);
        let dolby_vision_supported =
            hdr_supported && wide_gamut && (av_hdr || max_potential_edr_headroom >= 1.5);
        DisplayHdrInfo {
            hdr_supported,
            dolby_vision_supported,
            wide_gamut_supported: wide_gamut,
            current_edr_headroom,
            max_potential_edr_headroom,
            enabled,
            active: enabled && hdr_supported && active,
        }
    }

    /// Configures `CAMetalLayer.wantsExtendedDynamicRangeContent` and `colorspace`
    /// on the window's primary `WinitView` Metal layer so EDR/HDR output engages
    /// cleanly when `hdr_active` is true and reverts to strict sRGB when false.
    pub fn apply_metal_layer(window: &dyn Window, hdr_active: bool) {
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
            let view = &*(appkit.ns_view.as_ptr() as *const NSView);
            let layer: Option<Retained<AnyObject>> = msg_send![view, layer];
            let Some(layer) = layer else {
                return;
            };
            let supports_edr: bool =
                msg_send![&*layer, respondsToSelector: sel!(setWantsExtendedDynamicRangeContent:)];
            if supports_edr {
                let _: () = msg_send![&*layer, setWantsExtendedDynamicRangeContent: hdr_active];
            }
            let supports_cs: bool = msg_send![&*layer, respondsToSelector: sel!(setColorspace:)];
            if supports_cs {
                let name = if hdr_active {
                    CFString::from_static_string("kCGColorSpaceExtendedLinearSRGB")
                } else {
                    CFString::from_static_string("kCGColorSpaceSRGB")
                };
                let cs = CGColorSpaceCreateWithName(name.as_concrete_TypeRef());
                if !cs.is_null() {
                    let _: () = msg_send![&*layer, setColorspace: cs];
                    CFRelease(cs);
                }
            }
        }
    }

    /// Observes macOS display configuration / EDR headroom changes on the main
    /// queue and invokes `on_change`.
    pub fn observe_display_changes(on_change: impl Fn() + 'static) {
        let center = NSNotificationCenter::defaultCenter();
        let queue = NSOperationQueue::mainQueue();
        let block = RcBlock::new(move |_notification: std::ptr::NonNull<NSNotification>| {
            on_change();
        });
        // SAFETY: process-lifetime observer for screen parameter changes.
        let token = unsafe {
            center.addObserverForName_object_queue_usingBlock(
                Some(NSApplicationDidChangeScreenParametersNotification),
                None,
                Some(&queue),
                &block,
            )
        };
        std::mem::forget(token);
    }
}

#[cfg(not(target_os = "macos"))]
mod fallback {
    use winit::window::Window;

    use super::DisplayHdrInfo;

    #[must_use]
    pub fn detect(_window: Option<&dyn Window>, enabled: bool, active: bool) -> DisplayHdrInfo {
        DisplayHdrInfo {
            hdr_supported: active,
            dolby_vision_supported: false,
            wide_gamut_supported: active,
            current_edr_headroom: if active { 2.0 } else { 1.0 },
            max_potential_edr_headroom: if active { 2.0 } else { 1.0 },
            enabled,
            active: enabled && active,
        }
    }

    pub fn apply_metal_layer(_window: &dyn Window, _hdr_active: bool) {}

    pub fn observe_display_changes(_on_change: impl Fn() + 'static) {}
}

#[cfg(not(target_os = "macos"))]
pub use fallback::{apply_metal_layer, detect, observe_display_changes};
#[cfg(target_os = "macos")]
pub use macos::{apply_metal_layer, detect, observe_display_changes};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_display_hdr_info_is_safe_sdr() {
        let info = DisplayHdrInfo::default();
        assert!(!info.hdr_supported);
        assert!(!info.dolby_vision_supported);
        assert!(!info.active);
    }
}
