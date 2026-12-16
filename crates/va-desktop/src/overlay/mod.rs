// The overlay model and rasterizer are platform-independent, but their only
// production consumer is the Windows backend below (`win32.rs`); the
// non-Windows stub never touches them. Gate them to Windows plus test builds
// (their unit tests run on every platform) so a non-Windows binary does not
// carry — or report as dead — code it can never call.
#[cfg(any(windows, test))]
pub mod model;
#[cfg(any(windows, test))]
pub mod raster;

#[cfg(windows)]
mod win32;
#[cfg(not(windows))]
#[path = "win32_stub.rs"]
mod win32;

pub use win32::run_overlay_demo;
