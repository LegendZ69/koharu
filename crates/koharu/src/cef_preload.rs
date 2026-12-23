use std::{ffi::CString, os::unix::ffi::OsStrExt as _};

const FRAMEWORK_PATH: &str =
    "../Frameworks/Chromium Embedded Framework.framework/Chromium Embedded Framework";

/// Preloads the Chromium Embedded Framework dylib on the main thread before any
/// background threads (Tokio, Rayon, CoreText font preload, Metal GPU) start.
///
/// CEF's macOS dylib initializer installs Chromium's PartitionAlloc malloc zone
/// shim during `dlopen`; running that initializer concurrently with another
/// thread allocating or freeing CoreFoundation/CoreText objects triggers a
/// PartitionAlloc `EXC_BREAKPOINT` crash. Preloading while strictly
/// single-threaded lets `tauri-runtime-cef`'s later `cef_load_library` reuse
/// the initialized image without re-running static initializers, and keeps the
/// framework mapped across exit destructors.
pub fn preload() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(parent) = exe.parent() else {
        return;
    };
    let Ok(path) = parent.join(FRAMEWORK_PATH).canonicalize() else {
        return;
    };
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    // SAFETY: `cpath` is a valid NUL-terminated path to the bundled CEF
    // framework and uses the same `dlopen` flags as `cef_load_library`.
    let _ = unsafe {
        libc::dlopen(
            cpath.as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_FIRST,
        )
    };
}
