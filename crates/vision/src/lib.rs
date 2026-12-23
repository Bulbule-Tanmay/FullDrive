//! Screenshot of the primary monitor, downscaled for the model.

use anyhow::{bail, Context, Result};
use base64::Engine;
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, RgbaImage};
use std::io::Cursor;
use windows_sys::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetDIBits,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, SRCCOPY,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};

pub struct Screenshot {
    /// Size of the captured area in physical pixels (origin is 0,0).
    pub width: i32,
    pub height: i32,
    pub data_url: String,
}

/// Captures the primary monitor as a JPEG data URL no wider than `max_width`.
pub fn capture_primary(max_width: u32) -> Result<Screenshot> {
    // SAFETY: GetSystemMetrics has no preconditions.
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    if w <= 0 || h <= 0 {
        bail!("could not read the screen size");
    }
    let (rgba, width, height) = capture_gdi_rgba(0, 0, w, h)?;
    let jpeg = encode_jpeg_scaled(rgba, width, height, max_width)?;
    let data = base64::engine::general_purpose::STANDARD.encode(jpeg);
    Ok(Screenshot {
        width: w,
        height: h,
        data_url: format!("data:image/jpeg;base64,{data}"),
    })
}

fn capture_gdi_rgba(x: i32, y: i32, width: i32, height: i32) -> Result<(Vec<u8>, u32, u32)> {
    if width <= 0 || height <= 0 {
        bail!("invalid capture dimensions {width}x{height}");
    }
    // SAFETY: All GDI objects created here are released/deleted before returning.
    unsafe {
        let screen_dc = GetDC(std::ptr::null_mut());
        if screen_dc.is_null() {
            bail!("GetDC failed");
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(std::ptr::null_mut(), screen_dc);
            bail!("CreateCompatibleDC failed");
        }
        let bitmap = CreateCompatibleBitmap(screen_dc, width, height);
        if bitmap.is_null() {
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut(), screen_dc);
            bail!("CreateCompatibleBitmap failed");
        }
        let old = SelectObject(mem_dc, bitmap);
        let blt_ok = BitBlt(mem_dc, 0, 0, width, height, screen_dc, x, y, SRCCOPY);

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
        let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
        let lines = GetDIBits(
            mem_dc,
            bitmap,
            0,
            height as u32,
            bgra.as_mut_ptr() as *mut _,
            &mut bmi,
            DIB_RGB_COLORS,
        );

        SelectObject(mem_dc, old);
        DeleteObject(bitmap);
        DeleteDC(mem_dc);
        ReleaseDC(std::ptr::null_mut(), screen_dc);

        if blt_ok == 0 || lines == 0 {
            bail!("screen BitBlt/GetDIBits failed");
        }

        for px in bgra.as_chunks_mut::<4>().0 {
            px.swap(0, 2); // BGRA -> RGBA
            px[3] = 255;
        }
        Ok((bgra, width as u32, height as u32))
    }
}

/// Encodes RGBA pixels to PNG, downscaling proportionally if wider than `max_width`.
pub fn encode_png_scaled(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_width: u32,
) -> Result<(Vec<u8>, u32, u32)> {
    let img = RgbaImage::from_raw(width, height, rgba.to_vec())
        .context("RGBA buffer size does not match image dimensions")?;
    let scaled = if width > max_width {
        let new_h = ((height as f64) * (max_width as f64 / width as f64))
            .round()
            .max(1.0) as u32;
        image::imageops::resize(&img, max_width, new_h, FilterType::Triangle)
    } else {
        img
    };
    let (out_w, out_h) = scaled.dimensions();
    let mut png_bytes = Vec::new();
    scaled
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .context("failed to encode screenshot PNG")?;
    Ok((png_bytes, out_w, out_h))
}

/// JPEG keeps requests small, which matters for both speed and cloud cost.
pub fn encode_jpeg_scaled(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    max_width: u32,
) -> Result<Vec<u8>> {
    let img = RgbaImage::from_raw(width, height, rgba).context("bad screenshot buffer")?;
    let mut img = DynamicImage::ImageRgba8(img);
    if width > max_width {
        img = img.resize(max_width, height, FilterType::Triangle);
    }
    let mut out = Vec::new();
    img.to_rgb8()
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Jpeg)
        .context("failed to encode screenshot")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_and_encodes_jpeg() {
        let jpeg = encode_jpeg_scaled(vec![120u8; 4 * 200 * 100], 200, 100, 100).unwrap();
        let img = image::load_from_memory(&jpeg).unwrap();
        assert_eq!((img.width(), img.height()), (100, 50));
    }
}
