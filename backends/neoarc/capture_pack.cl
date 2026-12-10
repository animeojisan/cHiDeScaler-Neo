// Pack an Arc D3D11 BGRA8 capture image directly into NeoRIFE FP16 NCHW.
// The sampler returns canonical RGBA float channels for a BGRA image.
// RIFE uses edge replication for its 128-pixel padding, matching Neo's CPU
// fallback. Run once for each real input frame; slot 1 also fills timestep.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
const sampler_t capture_sampler = CLK_NORMALIZED_COORDS_FALSE |
                                  CLK_ADDRESS_CLAMP_TO_EDGE |
                                  CLK_FILTER_NEAREST;

__kernel void neoarc_pack_rife_frame(
    read_only image2d_t capture,
    __global half *tensor,
    int width, int height, int padded_width, int padded_height,
    int frame_slot, float timestep) {
    const int index = get_global_id(0);
    const int plane = padded_width * padded_height;
    if (index >= plane) return;
    const int x = min(index % padded_width, width - 1);
    const int y = min(index / padded_width, height - 1);
    const float4 rgba = read_imagef(capture, capture_sampler, (int2)(x, y));
    const int base = frame_slot * 3 * plane + index;
    tensor[base] = convert_half_rte(rgba.x);
    tensor[base + plane] = convert_half_rte(rgba.y);
    tensor[base + 2 * plane] = convert_half_rte(rgba.z);
    if (frame_slot == 1) tensor[6 * plane + index] = convert_half_rte(timestep);
}

// Pack the complete two-frame RIFE input with one D3D11/OpenCL ownership
// exchange and one kernel submission. Keep the per-frame kernel for fallback.
__kernel void neoarc_pack_rife_pair(
    read_only image2d_t first, read_only image2d_t second,
    __global half *tensor,
    int width, int height, int padded_width, int padded_height,
    float timestep) {
    const int index = get_global_id(0);
    const int plane = padded_width * padded_height;
    if (index >= plane) return;
    const int x = min(index % padded_width, width - 1);
    const int y = min(index / padded_width, height - 1);
    const float4 a = read_imagef(first, capture_sampler, (int2)(x, y));
    const float4 b = read_imagef(second, capture_sampler, (int2)(x, y));
    tensor[index] = convert_half_rte(a.x);
    tensor[plane + index] = convert_half_rte(a.y);
    tensor[2 * plane + index] = convert_half_rte(a.z);
    tensor[3 * plane + index] = convert_half_rte(b.x);
    tensor[4 * plane + index] = convert_half_rte(b.y);
    tensor[5 * plane + index] = convert_half_rte(b.z);
    tensor[6 * plane + index] = convert_half_rte(timestep);
}

// Advance an already packed A,B input to B,C. The three source and
// destination planes do not overlap; this is valid only when the caller has
// proved that the new A is exactly the previous B at the same geometry.
__kernel void neoarc_slide_rife_pair(
    read_only image2d_t next_frame, __global half *tensor,
    int width, int height, int padded_width, int padded_height,
    float timestep) {
    const int index = get_global_id(0);
    const int plane = padded_width * padded_height;
    if (index >= plane) return;
    const int x = min(index % padded_width, width - 1);
    const int y = min(index / padded_width, height - 1);
    const float4 c = read_imagef(next_frame, capture_sampler, (int2)(x, y));
    tensor[index] = tensor[3 * plane + index];
    tensor[plane + index] = tensor[4 * plane + index];
    tensor[2 * plane + index] = tensor[5 * plane + index];
    tensor[3 * plane + index] = convert_half_rte(c.x);
    tensor[4 * plane + index] = convert_half_rte(c.y);
    tensor[5 * plane + index] = convert_half_rte(c.z);
    tensor[6 * plane + index] = convert_half_rte(timestep);
}

// Output interop diagnostic: OpenCL writes an app-owned D3D11 RGBA8 texture
// that the existing WGL interop overlay can import without CPU pixel staging.
__kernel void neoarc_copy_capture_to_rgba(
    read_only image2d_t source, write_only image2d_t destination,
    int width, int height) {
    const int index = get_global_id(0);
    if (index >= width * height) return;
    const int2 xy = (int2)(index % width, index / width);
    write_imagef(destination, xy, read_imagef(source, capture_sampler, xy));
}

// Present a model-style FP16 NCHW RGB tensor after cropping its right/bottom
// padding to the source size. The tensor and D3D11 output stay on one Arc GPU.
__kernel void neoarc_present_fp16_nchw(
    __global const half *tensor, write_only image2d_t destination,
    int width, int height, int padded_width, int padded_height) {
    const int index = get_global_id(0);
    if (index >= width * height) return;
    const int x = index % width;
    const int y = index / width;
    const int plane = padded_width * padded_height;
    const int offset = y * padded_width + x;
    const float4 rgba = (float4)(convert_float(tensor[offset]),
                                 convert_float(tensor[plane + offset]),
                                 convert_float(tensor[2 * plane + offset]), 1.0f);
    write_imagef(destination, (int2)(x, y), clamp(rgba, 0.0f, 1.0f));
}

// Probe-only pattern. Vary every row and channel so stride, crop and channel
// ordering mistakes are visible through the D3D11/WGL output boundary.
__kernel void neoarc_probe_fill_pattern(
    __global half *tensor, int width, int height,
    int padded_width, int padded_height) {
    const int index = get_global_id(0);
    const int plane = padded_width * padded_height;
    if (index >= plane) return;
    const int x = index % padded_width;
    const int y = index / padded_width;
    const int x0 = min(x, width - 1);
    const int y0 = min(y, height - 1);
    tensor[index] = convert_half_rte(((x0 * 3 + y0 * 5) & 255) * (1.0f / 255.0f));
    tensor[plane + index] = convert_half_rte(((x0 * 7 + y0 * 11 + 17) & 255) * (1.0f / 255.0f));
    tensor[2 * plane + index] = convert_half_rte(((x0 * 13 + y0 * 19 + 29) & 255) * (1.0f / 255.0f));
}
