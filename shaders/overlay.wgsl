// An image as the page draws it: a window of it, averaged over u.k × u.k blocks, as opaque gray RGBA
// bytes (one u32 per pixel, ready for an ImageData). `alias Texel = f32;` or f16 is prepended
// (overlay.zig). Doing this on the device means the page reads back the pixels it shows instead
// of two full-size float images.
struct U {
    src_w: u32, src_h: u32,   // the image
    x0: u32, y0: u32,         // the window's first pixel
    w: u32, h: u32,           // the output, in blocks
    k: u32,                   // block side, image pixels
    at: u32,                  // first output word
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> img: array<Texel>;
@group(0) @binding(2) var<storage, read_write> rgba: array<u32>;

@compute @workgroup_size(8, 8)
fn view(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let bx = u.x0 + g.x * u.k;
    let by = u.y0 + g.y * u.k;
    let ex = min(bx + u.k, u.src_w);
    let ey = min(by + u.k, u.src_h);
    var s = 0.0;
    var n = 0.0;
    for (var y = by; y < ey; y++) {
        for (var x = bx; x < ex; x++) {
            s = s + clamp(f32(img[y * u.src_w + x]), 0.0, 1.0);
            n = n + 1.0;
        }
    }
    let v = u32(s / max(n, 1.0) * 255.0 + 0.5);
    rgba[u.at + g.y * u.w + g.x] = v | (v << 8u) | (v << 16u) | 0xff000000u;
}

// The whole image at u.w × u.h (each at most its own size): every output pixel is the mean of the
// area it covers, so a reduced copy does not alias. The keypoint steps' working image.
@group(0) @binding(3) var<storage, read_write> small: array<Texel>;
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let f = vec2f(f32(u.src_w), f32(u.src_h)) / vec2f(f32(u.w), f32(u.h));
    let a = vec2f(g.xy) * f;
    let b = a + f;
    let ex = min(u32(ceil(b.x)), u.src_w);
    let ey = min(u32(ceil(b.y)), u.src_h);
    var s = 0.0;
    var n = 0.0;
    for (var y = u32(a.y); y < ey; y++) {
        let wy = min(b.y, f32(y) + 1.0) - max(a.y, f32(y));
        for (var x = u32(a.x); x < ex; x++) {
            let w = wy * (min(b.x, f32(x) + 1.0) - max(a.x, f32(x)));
            s = s + w * f32(img[y * u.src_w + x]);
            n = n + w;
        }
    }
    small[g.y * u.w + g.x] = Texel(s / max(n, 1e-6));
}
