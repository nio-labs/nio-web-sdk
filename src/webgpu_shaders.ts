/**
 * WGSL WebGPU Compute Shaders for Nio `.gguf` Inference (`Q4_K`, `Q6_K`, `Q5_0`, `Q8_0`, `F32`).
 * All matvec kernels parallelize across weights *within* each block so all 64 threads stay busy.
 */

const COMMON_BYTE_HELPERS = /* wgsl */ `
fn read_u8(buf: ptr<storage, array<u32>, read>, byte_idx: u32) -> u32 {
    let w = (*buf)[byte_idx >> 2u];
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn read_i8(buf: ptr<storage, array<u32>, read>, byte_idx: u32) -> f32 {
    let b = read_u8(buf, byte_idx);
    let signed_i = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(signed_i);
}

fn read_u16(buf: ptr<storage, array<u32>, read>, byte_idx: u32) -> u32 {
    let wi = byte_idx >> 2u;
    let sh = (byte_idx & 3u) * 8u;
    let lo = (*buf)[wi];
    if (sh <= 16u) {
        return (lo >> sh) & 0xFFFFu;
    }
    let hi = (*buf)[wi + 1u];
    return ((lo >> 24u) | (hi << 8u)) & 0xFFFFu;
}

fn read_u32_unaligned(buf: ptr<storage, array<u32>, read>, byte_idx: u32) -> u32 {
    let wi = byte_idx >> 2u;
    let sh = (byte_idx & 3u) * 8u;
    let lo = (*buf)[wi];
    if (sh == 0u) {
        return lo;
    }
    let hi = (*buf)[wi + 1u];
    return (lo >> sh) | (hi << (32u - sh));
}

fn read_f16(buf: ptr<storage, array<u32>, read>, byte_idx: u32) -> f32 {
    // Software IEEE-754 f16 -> f32 so subnormal Q6_K/Q4_K scales (e.g. Qwen2.5-1.5B
    // token_embd/attn_v/ffn_down) are never flushed to zero by D3D12/Metal/Vulkan FTZ.
    let h = read_u16(buf, byte_idx);
    let sign_mask = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1Fu;
    let mant = h & 0x3FFu;
    if (exp == 0u) {
        let mag = f32(mant) * 5.960464477539063e-8; // mant * 2^-24 (normal f32)
        return select(mag, -mag, sign_mask != 0u);
    }
    if (exp == 31u) {
        return bitcast<f32>(sign_mask | 0x7F800000u | (mant << 13u));
    }
    return bitcast<f32>(sign_mask | ((exp + 112u) << 23u) | (mant << 13u));
}
`;

export const SHADER_MATVEC_Q4_K = /* wgsl */ `
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x + wg_id.y * 65535u;
    if (row >= params.rows) { return; }
    let tid = lid.x;
    let l = tid & 31u;          // 0..31 within each 32-byte half-pair
    let half_j = tid >> 5u;     // 0 or 1: processes j = half_j*2 and half_j*2+1
    let row_byte_base = row * params.blocks_per_row * 144u;
    var acc: f32 = 0.0;

    for (var blk: u32 = 0u; blk < params.blocks_per_row; blk = blk + 1u) {
        let bb = row_byte_base + blk * 144u;
        let d = read_f16(&weights, bb);
        let dmin = read_f16(&weights, bb + 2u);
        let x_base = blk * 256u;

        for (var k: u32 = 0u; k < 2u; k = k + 1u) {
            let j = half_j * 2u + k;
            let is0 = j * 2u;
            let is1 = is0 + 1u;
            var sc0: u32 = 0u; var mn0: u32 = 0u;
            var sc1: u32 = 0u; var mn1: u32 = 0u;
            if (is0 < 4u) {
                sc0 = read_u8(&weights, bb + 4u + is0) & 63u;
                mn0 = read_u8(&weights, bb + 4u + is0 + 4u) & 63u;
                sc1 = read_u8(&weights, bb + 4u + is1) & 63u;
                mn1 = read_u8(&weights, bb + 4u + is1 + 4u) & 63u;
            } else {
                let b_is0 = read_u8(&weights, bb + 4u + is0 + 4u);
                sc0 = (b_is0 & 0x0Fu) | ((read_u8(&weights, bb + 4u + is0 - 4u) >> 6u) << 4u);
                mn0 = (b_is0 >> 4u) | ((read_u8(&weights, bb + 4u + is0) >> 6u) << 4u);
                let b_is1 = read_u8(&weights, bb + 4u + is1 + 4u);
                sc1 = (b_is1 & 0x0Fu) | ((read_u8(&weights, bb + 4u + is1 - 4u) >> 6u) << 4u);
                mn1 = (b_is1 >> 4u) | ((read_u8(&weights, bb + 4u + is1) >> 6u) << 4u);
            }
            let d0 = d * f32(sc0); let m0 = dmin * f32(mn0);
            let d1 = d * f32(sc1); let m1 = dmin * f32(mn1);
            let qb = read_u8(&weights, bb + 16u + j * 32u + l);
            let x_sub = x_base + j * 64u;
            acc += (d0 * f32(qb & 0x0Fu) - m0) * x[x_sub + l]
                 + (d1 * f32(qb >> 4u) - m1) * x[x_sub + 32u + l];
        }
    }
    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { shared_sum[tid] += shared_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { y[row] = shared_sum[0]; }
}
`;

export const SHADER_MATVEC_Q6_K = /* wgsl */ `
// Q6_K block = 256 weights = 210 bytes: ql[128], qh[64], scales[16] (i8), d (f16)
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x + wg_id.y * 65535u;
    if (row >= params.rows) { return; }
    let tid = lid.x;
    let l = tid & 31u;
    let n = tid >> 5u; // 0 or 1
    let row_byte_base = row * params.blocks_per_row * 210u;
    var acc: f32 = 0.0;

    for (var blk: u32 = 0u; blk < params.blocks_per_row; blk = blk + 1u) {
        let bb = row_byte_base + blk * 210u;
        let d = read_f16(&weights, bb + 208u);
        let x_base = blk * 256u;

        let ql_off = bb + n * 64u;
        let qh_off = bb + 128u + n * 32u;
        let sc_off = bb + 192u + n * 8u;
        let y_off = x_base + n * 128u;
        let is_idx = l >> 4u;

        let ql0 = read_u8(&weights, ql_off + l);
        let ql32 = read_u8(&weights, ql_off + 32u + l);
        let qh = read_u8(&weights, qh_off + l);

        let q1 = i32((ql0 & 0x0Fu) | ((qh & 3u) << 4u)) - 32;
        let q2 = i32((ql32 & 0x0Fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
        let q3 = i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
        let q4 = i32((ql32 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;

        let s0 = d * read_i8(&weights, sc_off + is_idx);
        let s2 = d * read_i8(&weights, sc_off + is_idx + 2u);
        let s4 = d * read_i8(&weights, sc_off + is_idx + 4u);
        let s6 = d * read_i8(&weights, sc_off + is_idx + 6u);

        acc += s0 * f32(q1) * x[y_off + l]
             + s2 * f32(q2) * x[y_off + 32u + l]
             + s4 * f32(q3) * x[y_off + 64u + l]
             + s6 * f32(q4) * x[y_off + 96u + l];
    }
    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { shared_sum[tid] += shared_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { y[row] = shared_sum[0]; }
}
`;

export const SHADER_MATVEC_Q5_0 = /* wgsl */ `
// Q5_0 block = 32 weights = 22 bytes: d (f16, 2B), qh (u32, 4B), qs (16B)
// 4 rows per workgroup (16 threads per row) + 512-float workgroup shared-memory x_tile caching
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> x_tile: array<f32, 512>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 4u; // 0..3
    let lane = tid & 15u;      // 0..15
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 4u + row_in_wg;
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 22u;
    var acc: f32 = 0.0;

    var tile_blk: u32 = 0u;
    loop {
        if (tile_blk >= params.blocks_per_row) { break; }
        let tile_x_base = tile_blk * 32u;
        let tile_blocks = min(16u, params.blocks_per_row - tile_blk);
        let tile_elems = tile_blocks * 32u;

        var xi = tid;
        loop {
            if (xi >= tile_elems) { break; }
            x_tile[xi] = x[tile_x_base + xi];
            xi += 64u;
        }
        workgroupBarrier();

        if (row_valid && lane < tile_blocks) {
            let blk = tile_blk + lane;
            let bb = row_byte_base + blk * 22u;
            let d = read_f16(&weights, bb);
            let qh = read_u32_unaligned(&weights, bb + 2u);
            let tx = lane * 32u;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let qb = read_u8(&weights, bb + 6u + j);
                let xh0 = ((qh >> j) & 1u) << 4u;
                let xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
                let q0 = i32((qb & 0x0Fu) | xh0) - 16;
                let q1 = i32((qb >> 4u) | xh1) - 16;
                acc += d * (f32(q0) * x_tile[tx + j] + f32(q1) * x_tile[tx + 16u + j]);
            }
        }
        workgroupBarrier();
        tile_blk += 16u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();
    if (lane < 8u) { shared_sum[tid] += shared_sum[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { shared_sum[tid] += shared_sum[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { shared_sum[tid] += shared_sum[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        y[row] = shared_sum[tid] + shared_sum[tid + 1u];
    }
}
`;

export const SHADER_MATVEC_Q8_0 = /* wgsl */ `
// Q8_0 block = 32 weights = 34 bytes: d (f16, 2B), qs (32 x i8)
// 8 rows per workgroup (8 threads per row) + 256-float workgroup shared-memory x_tile caching
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> x_tile: array<f32, 256>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 3u; // 0..7
    let lane = tid & 7u;       // 0..7
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 8u + row_in_wg;
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 34u;
    var acc: f32 = 0.0;

    var tile_blk: u32 = 0u;
    loop {
        if (tile_blk >= params.blocks_per_row) { break; }
        let tile_x_base = tile_blk * 32u;
        let tile_blocks = min(8u, params.blocks_per_row - tile_blk);
        let tile_elems = tile_blocks * 32u;

        var xi = tid;
        loop {
            if (xi >= tile_elems) { break; }
            x_tile[xi] = x[tile_x_base + xi];
            xi += 64u;
        }
        workgroupBarrier();

        if (row_valid && lane < tile_blocks) {
            let blk = tile_blk + lane;
            let bb = row_byte_base + blk * 34u;
            let d = read_f16(&weights, bb);
            let tx = lane * 32u;
            for (var g: u32 = 0u; g < 8u; g = g + 1u) {
                let j = g * 4u;
                let w4 = read_u32_unaligned(&weights, bb + 2u + j);
                let q0 = f32(i32(w4 << 24u) >> 24);
                let q1 = f32(i32(w4 << 16u) >> 24);
                let q2 = f32(i32(w4 << 8u) >> 24);
                let q3 = f32(i32(w4) >> 24);
                acc += d * (q0 * x_tile[tx + j] + q1 * x_tile[tx + j + 1u] + q2 * x_tile[tx + j + 2u] + q3 * x_tile[tx + j + 3u]);
            }
        }
        workgroupBarrier();
        tile_blk += 8u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    // 8-lane reduction per row
    if (lane < 4u) { shared_sum[tid] += shared_sum[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { shared_sum[tid] += shared_sum[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        y[row] = shared_sum[tid] + shared_sum[tid + 1u];
    }
}
`;

export const SHADER_MATVEC_IQ4_NL = /* wgsl */ `
// IQ4_NL (type 20): 32 weights = 18 bytes (d: f16 2B, qs: 16B nibbles)
// 4 rows per workgroup (16 threads per row) + 512-float x_tile shared-memory caching
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> x_tile: array<f32, 512>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

const KVALUES_IQ4NL = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
);

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 4u; // 0..3
    let lane = tid & 15u;      // 0..15
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 4u + row_in_wg;
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 18u;
    var acc: f32 = 0.0;

    var tile_blk: u32 = 0u;
    loop {
        if (tile_blk >= params.blocks_per_row) { break; }
        let tile_x_base = tile_blk * 32u;
        let tile_blocks = min(16u, params.blocks_per_row - tile_blk);
        let tile_elems = tile_blocks * 32u;

        var xi = tid;
        loop {
            if (xi >= tile_elems) { break; }
            x_tile[xi] = x[tile_x_base + xi];
            xi += 64u;
        }
        workgroupBarrier();

        if (row_valid && lane < tile_blocks) {
            let blk = tile_blk + lane;
            let bb = row_byte_base + blk * 18u;
            let d = read_f16(&weights, bb);
            let tx = lane * 32u;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let qb = read_u8(&weights, bb + 2u + j);
                let w0 = KVALUES_IQ4NL[qb & 0x0Fu];
                let w1 = KVALUES_IQ4NL[qb >> 4u];
                acc += d * (w0 * x_tile[tx + j] + w1 * x_tile[tx + 16u + j]);
            }
        }
        workgroupBarrier();
        tile_blk += 16u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();
    if (lane < 8u) { shared_sum[tid] += shared_sum[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { shared_sum[tid] += shared_sum[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { shared_sum[tid] += shared_sum[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        y[row] = shared_sum[tid] + shared_sum[tid + 1u];
    }
}
`;

export const SHADER_MATVEC_IQ3_XXS = /* wgsl */ `
// IQ3_XXS (type 18): 256 weights = 98 bytes (d: f16 2B, qs: 64B, scales_and_signs: 32B)
struct Params { rows: u32, blocks_per_row: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> shared_sum: array<f32, 64>;
${COMMON_BYTE_HELPERS}

const KSIGNS_IQ2XS = array<u32, 128>(
    0u, 129u, 130u, 3u, 132u, 5u, 6u, 135u, 136u, 9u, 10u, 139u, 12u, 141u, 142u, 15u,
    144u, 17u, 18u, 147u, 20u, 149u, 150u, 23u, 24u, 153u, 154u, 27u, 156u, 29u, 30u, 159u,
    160u, 33u, 34u, 163u, 36u, 165u, 166u, 39u, 40u, 169u, 170u, 43u, 172u, 45u, 46u, 175u,
    48u, 177u, 178u, 51u, 180u, 53u, 54u, 183u, 184u, 57u, 58u, 187u, 60u, 189u, 190u, 63u,
    192u, 65u, 66u, 195u, 68u, 197u, 198u, 71u, 72u, 201u, 202u, 75u, 204u, 77u, 78u, 207u,
    80u, 209u, 210u, 83u, 212u, 85u, 86u, 215u, 216u, 89u, 90u, 219u, 92u, 221u, 222u, 95u,
    96u, 225u, 226u, 99u, 228u, 101u, 102u, 231u, 232u, 105u, 106u, 235u, 108u, 237u, 238u, 111u,
    240u, 113u, 114u, 243u, 116u, 245u, 246u, 119u, 120u, 249u, 250u, 123u, 252u, 125u, 126u, 255u
);

const IQ3XXS_GRID = array<u32, 256>(
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
);

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x + wg_id.y * 65535u;
    if (row >= params.rows) { return; }
    let tid = lid.x;
    let ib32 = tid >> 3u;       // 0..7 (32-weight sub-blocks)
    let sub = tid & 7u;         // 0..7 -> l = sub >> 1 (0..3), side = sub & 1 (0 or 1)
    let l = sub >> 1u;
    let side = sub & 1u;
    let row_byte_base = row * params.blocks_per_row * 98u;
    var acc: f32 = 0.0;

    for (var blk: u32 = 0u; blk < params.blocks_per_row; blk = blk + 1u) {
        let bb = row_byte_base + blk * 98u;
        let d = read_f16(&weights, bb);
        let aux32 = read_u32_unaligned(&weights, bb + 66u + 4u * ib32);
        let db = d * (0.5 + f32(aux32 >> 28u)) * 0.5;
        let signs = KSIGNS_IQ2XS[(aux32 >> (7u * l)) & 127u];
        let q_idx = read_u8(&weights, bb + 2u + ib32 * 8u + 2u * l + side);
        let grid = IQ3XXS_GRID[q_idx];
        let x_base = blk * 256u + ib32 * 32u + l * 8u + side * 4u;
        let sign_shift = side * 4u;

        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let gval = f32((grid >> (j * 8u)) & 0xFFu);
            let s = select(1.0, -1.0, ((signs >> (sign_shift + j)) & 1u) != 0u);
            acc += db * gval * s * x[x_base + j];
        }
    }
    shared_sum[tid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { shared_sum[tid] += shared_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { y[row] = shared_sum[0]; }
}
`;

export const SHADER_REPEAT_PENALTY = /* wgsl */ `
struct RepParams { count: u32, penalty: f32 }
@group(0) @binding(0) var<uniform> params: RepParams;
@group(0) @binding(1) var<storage, read> recent_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    if (i >= params.count) { return; }
    let tok = recent_ids[i];
    let v = logits[tok];
    if (v > 0.0) {
        logits[tok] = v / params.penalty;
    } else {
        logits[tok] = v * params.penalty;
    }
}
`;

export const SHADER_ARGMAX_STAGE1 = /* wgsl */ `
struct ArgmaxParams { len: u32 }
@group(0) @binding(0) var<uniform> params: ArgmaxParams;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<u32>;
var<workgroup> sm_val: array<f32, 64>;
var<workgroup> sm_id: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let wg = wg_id.x;
    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    var idx = wg * 64u + tid;
    let stride_g = 256u * 64u;
    loop {
        if (idx >= params.len) { break; }
        let v = logits[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
        idx += stride_g;
    }
    sm_val[tid] = best_v;
    sm_id[tid] = best_i;
    workgroupBarrier();
    var s = 32u;
    loop {
        if (s == 0u) { break; }
        if (tid < s && sm_val[tid + s] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + s];
            sm_id[tid] = sm_id[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        out_vals[wg] = sm_val[0];
        out_ids[wg] = sm_id[0];
    }
}
`;

export const SHADER_ARGMAX_STAGE2 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> in_vals: array<f32>;
@group(0) @binding(1) var<storage, read> in_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> result_id: array<u32>;
var<workgroup> sm_val: array<f32, 64>;
var<workgroup> sm_id: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var k: u32 = tid; k < 256u; k = k + 64u) {
        let v = in_vals[k];
        if (v > best_v) { best_v = v; best_i = in_ids[k]; }
    }
    sm_val[tid] = best_v;
    sm_id[tid] = best_i;
    workgroupBarrier();
    var s = 32u;
    loop {
        if (s == 0u) { break; }
        if (tid < s && sm_val[tid + s] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + s];
            sm_id[tid] = sm_id[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) { result_id[0] = sm_id[0]; }
}
`;

export const SHADER_LORA_DELTA = /* wgsl */ `
// Computes y[row] += scale * sum_{r=0..rank-1} B[row * rank + r] * dot(A[r * in_dim ..], x[0..in_dim])
struct LoraParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
}
@group(0) @binding(0) var<uniform> params: LoraParams;
@group(0) @binding(1) var<storage, read> lora_a: array<f32>;
@group(0) @binding(2) var<storage, read> lora_b: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> a_proj: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    // Step 1: Each thread tid < rank computes a_proj[tid] = dot(A[tid, :], x)
    if (tid < params.rank && tid < 64u) {
        let a_base = tid * params.in_dim;
        var s: f32 = 0.0;
        for (var i: u32 = 0u; i < params.in_dim; i = i + 1u) {
            s += lora_a[a_base + i] * x[i];
        }
        a_proj[tid] = s * params.scale;
    }
    workgroupBarrier();

    // Step 2: Each thread computes one output row in this workgroup's 64-row tile
    let row = (wg_id.x + wg_id.y * 65535u) * 64u + tid;
    if (row >= params.out_dim) {
        return;
    }
    let b_base = row * params.rank;
    var acc: f32 = 0.0;
    let r_lim = min(params.rank, 64u);
    for (var r: u32 = 0u; r < r_lim; r = r + 1u) {
        acc += lora_b[b_base + r] * a_proj[r];
    }
    y[row] += acc;
}
`;

export const SHADER_LORA_PROJ_A = /* wgsl */ `
// Pass 1: a_proj[r] = scale * dot(lora_a[r, :], x) with coalesced reads across in_dim
struct LoraParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
}
@group(0) @binding(0) var<uniform> params: LoraParams;
@group(0) @binding(1) var<storage, read> lora_a: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> a_proj: array<f32>;
var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg_id.x;
    if (r >= params.rank) { return; }
    let tid = lid.x;
    let a_base = r * params.in_dim;
    var acc: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= params.in_dim) { break; }
        acc += lora_a[a_base + i] * x[i];
        i += 64u;
    }
    partial[tid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        a_proj[r] = partial[0] * params.scale;
    }
}
`;

export const SHADER_LORA_PROJ_B = /* wgsl */ `
// Pass 2: y[row] += sum_{r=0..rank-1} lora_b[row * rank + r] * a_proj[r]
struct LoraParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
}
@group(0) @binding(0) var<uniform> params: LoraParams;
@group(0) @binding(1) var<storage, read> lora_b: array<f32>;
@group(0) @binding(2) var<storage, read> a_proj: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> a_shared: array<f32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let r_lim = min(params.rank, 256u);
    var ri = tid;
    loop {
        if (ri >= r_lim) { break; }
        a_shared[ri] = a_proj[ri];
        ri += 64u;
    }
    workgroupBarrier();

    let row = (wg_id.x + wg_id.y * 65535u) * 64u + tid;
    if (row >= params.out_dim) { return; }
    let b_base = row * params.rank;
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < r_lim; r = r + 1u) {
        acc += lora_b[b_base + r] * a_shared[r];
    }
    y[row] += acc;
}
`;

export const SHADER_RMSNORM = /* wgsl */ `
struct RmsParams { dim: u32, eps: f32 }
@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> partial_sq: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var sq: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= params.dim) { break; }
        let v = x[i];
        sq += v * v;
        i += 64u;
    }
    partial_sq[tid] = sq;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { partial_sq[tid] += partial_sq[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rms_inv = inverseSqrt(partial_sq[0] / f32(params.dim) + params.eps);
    i = tid;
    loop {
        if (i >= params.dim) { break; }
        out[i] = x[i] * rms_inv * weight[i];
        i += 64u;
    }
}
`;

export const SHADER_ADD_VEC = /* wgsl */ `
struct Params { dim: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.dim) { dst[i] += src[i]; }
}
`;

export const SHADER_SWIGLU = /* wgsl */ `
struct Params { dim: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.dim) {
        let g = gate[i];
        gate[i] = (g / (1.0 + exp(-g))) * up[i];
    }
}
`;

export const SHADER_ROPE_AND_CACHE = /* wgsl */ `
struct RopeParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    freq_base: f32,
    is_neox: u32,
}
@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dim = params.head_dim >> 1u;
    let total_q_pairs = params.n_heads * half_dim;
    let idx = gid.x;
    if (idx < total_q_pairs) {
        let h = idx / half_dim;
        let i = idx % half_dim;
        let freq = 1.0 / pow(params.freq_base, f32(2u * i) / f32(params.head_dim));
        let theta = f32(params.pos) * freq;
        let c = cos(theta);
        let s = sin(theta);

        let idx0 = select(2u * i, i, params.is_neox != 0u);
        let idx1 = select(2u * i + 1u, i + half_dim, params.is_neox != 0u);

        let q_base = h * params.head_dim;
        let q0 = q[q_base + idx0];
        let q1 = q[q_base + idx1];
        q[q_base + idx0] = q0 * c - q1 * s;
        q[q_base + idx1] = q0 * s + q1 * c;

        if (h < params.n_kv_heads) {
            let k_base = h * params.head_dim;
            let k0 = k[k_base + idx0];
            let k1 = k[k_base + idx1];
            let kr0 = k0 * c - k1 * s;
            let kr1 = k0 * s + k1 * c;
            k[k_base + idx0] = kr0;
            k[k_base + idx1] = kr1;

            let kv_dim = params.n_kv_heads * params.head_dim;
            let cache_base = params.pos * kv_dim + k_base;
            k_cache[cache_base + idx0] = kr0;
            k_cache[cache_base + idx1] = kr1;
            v_cache[cache_base + idx0] = v[k_base + idx0];
            v_cache[cache_base + idx1] = v[k_base + idx1];
        }
    }
}
`;

export const SHADER_GQA_ATTENTION = /* wgsl */ `
struct AttParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
}
@group(0) @binding(0) var<uniform> params: AttParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> scores: array<f32, 1024>;
var<workgroup> reduce_buf: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg_id.x;
    if (h >= params.n_heads) { return; }
    let tid = lid.x;
    let kv_mul = params.n_heads / params.n_kv_heads;
    let kv_h = h / kv_mul;
    let kv_dim = params.n_kv_heads * params.head_dim;
    let q_base = h * params.head_dim;
    let scale = 1.0 / sqrt(f32(params.head_dim));
    let seq_len = params.pos + 1u;

    var max_val: f32 = -1e30;
    var t = tid;
    loop {
        if (t >= seq_len) { break; }
        let k_base = t * kv_dim + kv_h * params.head_dim;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
            dot += q[q_base + d] * k_cache[k_base + d];
        }
        let sc = dot * scale;
        scores[t] = sc;
        if (sc > max_val) { max_val = sc; }
        t += 64u;
    }
    reduce_buf[tid] = max_val;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride && reduce_buf[tid + stride] > reduce_buf[tid]) {
            reduce_buf[tid] = reduce_buf[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let global_max = reduce_buf[0];
    workgroupBarrier();

    var exp_sum: f32 = 0.0;
    t = tid;
    loop {
        if (t >= seq_len) { break; }
        let e = exp(scores[t] - global_max);
        scores[t] = e;
        exp_sum += e;
        t += 64u;
    }
    reduce_buf[tid] = exp_sum;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { reduce_buf[tid] += reduce_buf[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_sum = 1.0 / max(reduce_buf[0], 1e-12);
    workgroupBarrier();

    var d = tid;
    loop {
        if (d >= params.head_dim) { break; }
        var acc: f32 = 0.0;
        for (var tt: u32 = 0u; tt < seq_len; tt = tt + 1u) {
            let v_base = tt * kv_dim + kv_h * params.head_dim;
            acc += (scores[tt] * inv_sum) * v_cache[v_base + d];
        }
        out[q_base + d] = acc;
        d += 64u;
    }
}
`;

// ============================================================================
// Batched Prompt Prefill Shaders (8 tokens per weight-read tile -> ~8x faster TTFT)
// ============================================================================

export const SHADER_RMSNORM_BATCH = /* wgsl */ `
struct RmsParams { dim: u32, eps: f32 }
@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> partial_sq: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let base = wg_id.x * params.dim;
    var sq: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= params.dim) { break; }
        let v = x[base + i];
        sq += v * v;
        i += 64u;
    }
    partial_sq[tid] = sq;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { partial_sq[tid] += partial_sq[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rms_inv = inverseSqrt(partial_sq[0] / f32(params.dim) + params.eps);
    i = tid;
    loop {
        if (i >= params.dim) { break; }
        out[base + i] = x[base + i] * rms_inv * weight[i];
        i += 64u;
    }
}
`;

export const SHADER_RMSNORM_HEADS_INPLACE = /* wgsl */ `
struct HeadNormParams { head_dim: u32, eps: f32 }
@group(0) @binding(0) var<uniform> params: HeadNormParams;
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
var<workgroup> partial_sq: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let base = wg_id.x * params.head_dim;
    var sq: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= params.head_dim) { break; }
        let v = buf[base + i];
        sq += v * v;
        i += 64u;
    }
    partial_sq[tid] = sq;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { partial_sq[tid] += partial_sq[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rms_inv = inverseSqrt(partial_sq[0] / f32(params.head_dim) + params.eps);
    i = tid;
    loop {
        if (i >= params.head_dim) { break; }
        buf[base + i] = buf[base + i] * rms_inv * weight[i];
        i += 64u;
    }
}
`;

export const SHADER_ADD_VEC_BATCH = /* wgsl */ `
struct Params { total_elems: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.total_elems) { dst[i] += src[i]; }
}
`;

export const SHADER_BIAS_ADD_BATCH = /* wgsl */ `
struct Params { dim: u32, batch_len: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg_id: vec3<u32>) {
    let i = gid.x;
    let t = wg_id.y;
    if (i < params.dim && t < params.batch_len) {
        dst[t * params.dim + i] += bias[i];
    }
}
`;

export const SHADER_SWIGLU_BATCH = /* wgsl */ `
struct Params { total_elems: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.total_elems) {
        let g = gate[i];
        gate[i] = (g / (1.0 + exp(-g))) * up[i];
    }
}
`;

export const SHADER_ROPE_AND_CACHE_BATCH = /* wgsl */ `
struct RopeBatchParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    freq_base: f32,
    is_neox: u32,
    batch_len: u32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: RopeBatchParams;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg_id: vec3<u32>) {
    let t = wg_id.y;
    if (t >= params.batch_len) { return; }
    let half_dim = params.head_dim >> 1u;
    let total_q_pairs = params.n_heads * half_dim;
    let idx = gid.x;
    if (idx < total_q_pairs) {
        let h = idx / half_dim;
        let i = idx % half_dim;
        let pos = params.start_pos + t;
        let freq = 1.0 / pow(params.freq_base, f32(2u * i) / f32(params.head_dim));
        let theta = f32(pos) * freq;
        let c = cos(theta);
        let s = sin(theta);

        let idx0 = select(2u * i, i, params.is_neox != 0u);
        let idx1 = select(2u * i + 1u, i + half_dim, params.is_neox != 0u);

        let q_dim = params.n_heads * params.head_dim;
        let q_base = t * q_dim + h * params.head_dim;
        let q0 = q[q_base + idx0];
        let q1 = q[q_base + idx1];
        q[q_base + idx0] = q0 * c - q1 * s;
        q[q_base + idx1] = q0 * s + q1 * c;

        if (h < params.n_kv_heads) {
            let kv_dim = params.n_kv_heads * params.head_dim;
            let k_base = t * kv_dim + h * params.head_dim;
            let k0 = k[k_base + idx0];
            let k1 = k[k_base + idx1];
            let kr0 = k0 * c - k1 * s;
            let kr1 = k0 * s + k1 * c;
            k[k_base + idx0] = kr0;
            k[k_base + idx1] = kr1;

            let cache_base = pos * kv_dim + h * params.head_dim;
            k_cache[cache_base + idx0] = kr0;
            k_cache[cache_base + idx1] = kr1;
            v_cache[cache_base + idx0] = v[k_base + idx0];
            v_cache[cache_base + idx1] = v[k_base + idx1];
        }
    }
}
`;

export const SHADER_GQA_ATTENTION_BATCH = /* wgsl */ `
struct AttBatchParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    batch_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: AttBatchParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> scores: array<f32, 1024>;
var<workgroup> reduce_buf: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg_id.x;
    let b = wg_id.y;
    if (h >= params.n_heads || b >= params.batch_len) { return; }
    let tid = lid.x;
    let kv_mul = params.n_heads / params.n_kv_heads;
    let kv_h = h / kv_mul;
    let q_dim = params.n_heads * params.head_dim;
    let kv_dim = params.n_kv_heads * params.head_dim;
    let q_base = b * q_dim + h * params.head_dim;
    let scale = 1.0 / sqrt(f32(params.head_dim));
    let seq_len = params.start_pos + b + 1u;

    var max_val: f32 = -1e30;
    var t = tid;
    loop {
        if (t >= seq_len) { break; }
        let k_base = t * kv_dim + kv_h * params.head_dim;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
            dot += q[q_base + d] * k_cache[k_base + d];
        }
        let sc = dot * scale;
        scores[t] = sc;
        if (sc > max_val) { max_val = sc; }
        t += 64u;
    }
    reduce_buf[tid] = max_val;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride && reduce_buf[tid + stride] > reduce_buf[tid]) {
            reduce_buf[tid] = reduce_buf[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let global_max = reduce_buf[0];
    workgroupBarrier();

    var exp_sum: f32 = 0.0;
    t = tid;
    loop {
        if (t >= seq_len) { break; }
        let e = exp(scores[t] - global_max);
        scores[t] = e;
        exp_sum += e;
        t += 64u;
    }
    reduce_buf[tid] = exp_sum;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { reduce_buf[tid] += reduce_buf[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_sum = 1.0 / max(reduce_buf[0], 1e-12);
    workgroupBarrier();

    var d = tid;
    loop {
        if (d >= params.head_dim) { break; }
        var acc: f32 = 0.0;
        for (var tt: u32 = 0u; tt < seq_len; tt = tt + 1u) {
            let v_base = tt * kv_dim + kv_h * params.head_dim;
            acc += (scores[tt] * inv_sum) * v_cache[v_base + d];
        }
        out[q_base + d] = acc;
        d += 64u;
    }
}
`;

export const SHADER_LORA_DELTA_BATCH = /* wgsl */ `
struct LoraBatchParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
    batch_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: LoraBatchParams;
@group(0) @binding(1) var<storage, read> lora_a: array<f32>;
@group(0) @binding(2) var<storage, read> lora_b: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> a_proj: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let b = wg_id.z;
    if (b >= params.batch_len) { return; }
    let x_base = b * params.in_dim;
    if (tid < params.rank && tid < 64u) {
        let a_base = tid * params.in_dim;
        var s: f32 = 0.0;
        for (var i: u32 = 0u; i < params.in_dim; i = i + 1u) {
            s += lora_a[a_base + i] * x[x_base + i];
        }
        a_proj[tid] = s * params.scale;
    }
    workgroupBarrier();

    let row = (wg_id.x + wg_id.y * 65535u) * 64u + tid;
    if (row >= params.out_dim) { return; }
    let b_base = row * params.rank;
    var acc: f32 = 0.0;
    let r_lim = min(params.rank, 64u);
    for (var r: u32 = 0u; r < r_lim; r = r + 1u) {
        acc += lora_b[b_base + r] * a_proj[r];
    }
    y[b * params.out_dim + row] += acc;
}
`;

export const SHADER_LORA_PROJ_A_BATCH = /* wgsl */ `
struct LoraBatchParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
    batch_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: LoraBatchParams;
@group(0) @binding(1) var<storage, read> lora_a: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> a_proj: array<f32>;
var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg_id.x;
    let b = wg_id.z;
    if (r >= params.rank || b >= params.batch_len) { return; }
    let tid = lid.x;
    let a_base = r * params.in_dim;
    let x_base = b * params.in_dim;
    var acc: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= params.in_dim) { break; }
        acc += lora_a[a_base + i] * x[x_base + i];
        i += 64u;
    }
    partial[tid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        a_proj[b * params.rank + r] = partial[0] * params.scale;
    }
}
`;

export const SHADER_LORA_PROJ_B_BATCH = /* wgsl */ `
struct LoraBatchParams {
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
    batch_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: LoraBatchParams;
@group(0) @binding(1) var<storage, read> lora_b: array<f32>;
@group(0) @binding(2) var<storage, read> a_proj: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> a_shared: array<f32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg_id.z;
    if (b >= params.batch_len) { return; }
    let tid = lid.x;
    let r_lim = min(params.rank, 256u);
    let a_off = b * params.rank;
    var ri = tid;
    loop {
        if (ri >= r_lim) { break; }
        a_shared[ri] = a_proj[a_off + ri];
        ri += 64u;
    }
    workgroupBarrier();

    let row = (wg_id.x + wg_id.y * 65535u) * 64u + tid;
    if (row >= params.out_dim) { return; }
    let b_base = row * params.rank;
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < r_lim; r = r + 1u) {
        acc += lora_b[b_base + r] * a_shared[r];
    }
    y[b * params.out_dim + row] += acc;
}
`;

const BATCH_MAT_HEADER = /* wgsl */ `
struct BatchMatParams { rows: u32, blocks_per_row: u32, cols: u32, batch_len: u32 }
@group(0) @binding(0) var<uniform> params: BatchMatParams;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> shared_sum: array<array<f32, 8>, 64>;
${COMMON_BYTE_HELPERS}
`;

export const SHADER_MATMUL_Q4_K_BATCH = /* wgsl */ `
${BATCH_MAT_HEADER}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x + wg_id.y * 65535u;
    let t_base = wg_id.z * 8u;
    if (row >= params.rows || t_base >= params.batch_len) { return; }
    let t_cnt = min(8u, params.batch_len - t_base);
    let tid = lid.x;
    let l = tid & 31u;
    let half_j = tid >> 5u;
    let row_byte_base = row * params.blocks_per_row * 144u;
    var acc: array<f32, 8>;

    for (var blk: u32 = 0u; blk < params.blocks_per_row; blk = blk + 1u) {
        let bb = row_byte_base + blk * 144u;
        let d = read_f16(&weights, bb);
        let dmin = read_f16(&weights, bb + 2u);
        let x_base = blk * 256u;

        for (var k: u32 = 0u; k < 2u; k = k + 1u) {
            let j = half_j * 2u + k;
            let is0 = j * 2u;
            let is1 = is0 + 1u;
            var sc0: u32 = 0u; var mn0: u32 = 0u;
            var sc1: u32 = 0u; var mn1: u32 = 0u;
            if (is0 < 4u) {
                sc0 = read_u8(&weights, bb + 4u + is0) & 63u;
                mn0 = read_u8(&weights, bb + 4u + is0 + 4u) & 63u;
                sc1 = read_u8(&weights, bb + 4u + is1) & 63u;
                mn1 = read_u8(&weights, bb + 4u + is1 + 4u) & 63u;
            } else {
                let b_is0 = read_u8(&weights, bb + 4u + is0 + 4u);
                sc0 = (b_is0 & 0x0Fu) | ((read_u8(&weights, bb + 4u + is0 - 4u) >> 6u) << 4u);
                mn0 = (b_is0 >> 4u) | ((read_u8(&weights, bb + 4u + is0) >> 6u) << 4u);
                let b_is1 = read_u8(&weights, bb + 4u + is1 + 4u);
                sc1 = (b_is1 & 0x0Fu) | ((read_u8(&weights, bb + 4u + is1 - 4u) >> 6u) << 4u);
                mn1 = (b_is1 >> 4u) | ((read_u8(&weights, bb + 4u + is1) >> 6u) << 4u);
            }
            let qb = read_u8(&weights, bb + 16u + j * 32u + l);
            let w0 = d * f32(sc0) * f32(qb & 0x0Fu) - dmin * f32(mn0);
            let w1 = d * f32(sc1) * f32(qb >> 4u) - dmin * f32(mn1);
            let x_sub = x_base + j * 64u;
            for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                let x_off = (t_base + tb) * params.cols + x_sub;
                acc[tb] += w0 * x[x_off + l] + w1 * x[x_off + 32u + l];
            }
        }
    }
    for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
        shared_sum[tid][tb] = acc[tb];
    }
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                shared_sum[tid][tb] += shared_sum[tid + stride][tb];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            y[(t_base + tb) * params.rows + row] = shared_sum[0][tb];
        }
    }
}
`;

export const SHADER_MATMUL_Q6_K_BATCH = /* wgsl */ `
${BATCH_MAT_HEADER}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x + wg_id.y * 65535u;
    let t_base = wg_id.z * 8u;
    if (row >= params.rows || t_base >= params.batch_len) { return; }
    let t_cnt = min(8u, params.batch_len - t_base);
    let tid = lid.x;
    let l = tid & 31u;
    let n = tid >> 5u;
    let row_byte_base = row * params.blocks_per_row * 210u;
    var acc: array<f32, 8>;

    for (var blk: u32 = 0u; blk < params.blocks_per_row; blk = blk + 1u) {
        let bb = row_byte_base + blk * 210u;
        let d = read_f16(&weights, bb + 208u);
        let y_off = blk * 256u + n * 128u;
        let ql_off = bb + n * 64u;
        let qh_off = bb + 128u + n * 32u;
        let sc_off = bb + 192u + n * 8u;
        let is_idx = l >> 4u;

        let ql0 = read_u8(&weights, ql_off + l);
        let ql32 = read_u8(&weights, ql_off + 32u + l);
        let qh = read_u8(&weights, qh_off + l);

        let w0 = d * read_i8(&weights, sc_off + is_idx) * f32(i32((ql0 & 0x0Fu) | ((qh & 3u) << 4u)) - 32);
        let w1 = d * read_i8(&weights, sc_off + is_idx + 2u) * f32(i32((ql32 & 0x0Fu) | (((qh >> 2u) & 3u) << 4u)) - 32);
        let w2 = d * read_i8(&weights, sc_off + is_idx + 4u) * f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
        let w3 = d * read_i8(&weights, sc_off + is_idx + 6u) * f32(i32((ql32 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);

        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            let x_off = (t_base + tb) * params.cols + y_off;
            acc[tb] += w0 * x[x_off + l] + w1 * x[x_off + 32u + l] + w2 * x[x_off + 64u + l] + w3 * x[x_off + 96u + l];
        }
    }
    for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
        shared_sum[tid][tb] = acc[tb];
    }
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                shared_sum[tid][tb] += shared_sum[tid + stride][tb];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            y[(t_base + tb) * params.rows + row] = shared_sum[0][tb];
        }
    }
}
`;

export const SHADER_MATMUL_Q5_0_BATCH = /* wgsl */ `
${BATCH_MAT_HEADER}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 4u;
    let lane = tid & 15u;
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 4u + row_in_wg;
    let t_base = wg_id.z * 8u;
    if (t_base >= params.batch_len) { return; }
    let t_cnt = min(8u, params.batch_len - t_base);
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 22u;
    var acc: array<f32, 8>;

    if (row_valid) {
        var blk = lane;
        loop {
            if (blk >= params.blocks_per_row) { break; }
            let bb = row_byte_base + blk * 22u;
            let d = read_f16(&weights, bb);
            let qh = read_u32_unaligned(&weights, bb + 2u);
            let xb = blk * 32u;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let qb = read_u8(&weights, bb + 6u + j);
                let xh0 = ((qh >> j) & 1u) << 4u;
                let xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
                let w0 = d * f32(i32((qb & 0x0Fu) | xh0) - 16);
                let w1 = d * f32(i32((qb >> 4u) | xh1) - 16);
                for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                    let x_off = (t_base + tb) * params.cols + xb;
                    acc[tb] += w0 * x[x_off + j] + w1 * x[x_off + 16u + j];
                }
            }
            blk += 16u;
        }
    }
    for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] = acc[tb]; }
    workgroupBarrier();
    if (lane < 8u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 8u][tb]; } }
    workgroupBarrier();
    if (lane < 4u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 4u][tb]; } }
    workgroupBarrier();
    if (lane < 2u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 2u][tb]; } }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            y[(t_base + tb) * params.rows + row] = shared_sum[tid][tb] + shared_sum[tid + 1u][tb];
        }
    }
}
`;

export const SHADER_MATMUL_Q8_0_BATCH = /* wgsl */ `
${BATCH_MAT_HEADER}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 3u;
    let lane = tid & 7u;
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 8u + row_in_wg;
    let t_base = wg_id.z * 8u;
    if (t_base >= params.batch_len) { return; }
    let t_cnt = min(8u, params.batch_len - t_base);
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 34u;
    var acc: array<f32, 8>;

    if (row_valid) {
        var blk = lane;
        loop {
            if (blk >= params.blocks_per_row) { break; }
            let bb = row_byte_base + blk * 34u;
            let d = read_f16(&weights, bb);
            let xb = blk * 32u;
            for (var g: u32 = 0u; g < 8u; g = g + 1u) {
                let j = g * 4u;
                let w4 = read_u32_unaligned(&weights, bb + 2u + j);
                let q0 = d * f32(i32(w4 << 24u) >> 24);
                let q1 = d * f32(i32(w4 << 16u) >> 24);
                let q2 = d * f32(i32(w4 << 8u) >> 24);
                let q3 = d * f32(i32(w4) >> 24);
                for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                    let x_off = (t_base + tb) * params.cols + xb + j;
                    acc[tb] += q0 * x[x_off] + q1 * x[x_off + 1u] + q2 * x[x_off + 2u] + q3 * x[x_off + 3u];
                }
            }
            blk += 8u;
        }
    }
    for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] = acc[tb]; }
    workgroupBarrier();
    if (lane < 4u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 4u][tb]; } }
    workgroupBarrier();
    if (lane < 2u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 2u][tb]; } }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            y[(t_base + tb) * params.rows + row] = shared_sum[tid][tb] + shared_sum[tid + 1u][tb];
        }
    }
}
`;

export const SHADER_MATMUL_IQ4_NL_BATCH = /* wgsl */ `
${BATCH_MAT_HEADER}
const KVALUES_IQ4NL = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
);
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_in_wg = tid >> 4u;
    let lane = tid & 15u;
    let wg_linear = wg_id.x + wg_id.y * 65535u;
    let row = wg_linear * 4u + row_in_wg;
    let t_base = wg_id.z * 8u;
    if (t_base >= params.batch_len) { return; }
    let t_cnt = min(8u, params.batch_len - t_base);
    let row_valid = row < params.rows;
    let row_byte_base = row * params.blocks_per_row * 18u;
    var acc: array<f32, 8>;

    if (row_valid) {
        var blk = lane;
        loop {
            if (blk >= params.blocks_per_row) { break; }
            let bb = row_byte_base + blk * 18u;
            let d = read_f16(&weights, bb);
            let xb = blk * 32u;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let qb = read_u8(&weights, bb + 2u + j);
                let w0 = d * KVALUES_IQ4NL[qb & 0x0Fu];
                let w1 = d * KVALUES_IQ4NL[qb >> 4u];
                for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
                    let x_off = (t_base + tb) * params.cols + xb;
                    acc[tb] += w0 * x[x_off + j] + w1 * x[x_off + 16u + j];
                }
            }
            blk += 16u;
        }
    }
    for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] = acc[tb]; }
    workgroupBarrier();
    if (lane < 8u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 8u][tb]; } }
    workgroupBarrier();
    if (lane < 4u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 4u][tb]; } }
    workgroupBarrier();
    if (lane < 2u) { for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) { shared_sum[tid][tb] += shared_sum[tid + 2u][tb]; } }
    workgroupBarrier();
    if (lane == 0u && row_valid) {
        for (var tb: u32 = 0u; tb < t_cnt; tb = tb + 1u) {
            y[(t_base + tb) * params.rows + row] = shared_sum[tid][tb] + shared_sum[tid + 1u][tb];
        }
    }
}
`;

