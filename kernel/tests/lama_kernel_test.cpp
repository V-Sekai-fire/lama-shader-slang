/*
 * tests/lama_kernel_test.cpp
 *
 * CPU validation harness for the slangc-cpp emitted kernels.
 * Each kernel emit is included in a separate namespace so symbols
 * do not collide. The harness populates input buffers with known
 * values, invokes the kernel as a single dispatch, and asserts
 * the output matches an independent C++ reference.
 */

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

// ---- lama_maskblend -------------------------------------------------
namespace maskblend {
  #include "lama_maskblend_emit.cpp"
}

using float4 = maskblend::Vector<float, 4>;

static bool near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

int main() {
    // --- lama_maskblend test ------------------------------------------
    {
        constexpr uint32_t W = 4, H = 4;
        constexpr uint32_t N = W * H;

        // Inputs
        std::vector<float4> src(N, float4(1.0f, 0.0f, 0.0f, 1.0f));
        std::vector<float>  mask(N);
        for (uint32_t i = 0; i < N; ++i) {
            mask[i] = (i % 2 == 0) ? 1.0f : 0.0f;  // checker mask
        }

        // Output
        std::vector<float4> out(N);

        // Params struct (imageSize + fillColor)
        maskblend::Params_0 params{};
        params.imageSize_0 = maskblend::Vector<uint32_t, 2>(W, H);
        params.fillColor_0 = maskblend::Vector<float, 3>(0.0f, 1.0f, 0.0f);  // green fill

        // Global params (buffer bindings + params pointer)
        maskblend::GlobalParams_0 gp{};
        gp.srcRGBA_0.data  = src.data();   gp.srcRGBA_0.count  = src.size();
        gp.mask_0.data     = mask.data();  gp.mask_0.count     = mask.size();
        gp.outRGBA_0.data  = out.data();   gp.outRGBA_0.count  = out.size();
        gp.params_0        = &params;

        // Dispatch one group of 8x8 threads (covers 4x4 image)
        maskblend::ComputeVaryingInput vi{};
        vi.startGroupID = maskblend::uint3(0, 0, 0);
        vi.endGroupID   = maskblend::uint3(1, 1, 1);
        maskblend::main_0(&vi, nullptr, &gp);

        // Validate against C++ reference
        uint32_t errors = 0;
        for (uint32_t i = 0; i < N; ++i) {
            float m = mask[i];
            float4 ref;
            ref.x = (1.0f - m) * 0.0f + m * 1.0f;  // R
            ref.y = (1.0f - m) * 1.0f + m * 0.0f;  // G
            ref.z = (1.0f - m) * 0.0f + m * 0.0f;  // B
            ref.w = 1.0f;                            // A

            if (!near(out[i].x, ref.x) ||
                !near(out[i].y, ref.y) ||
                !near(out[i].z, ref.z) ||
                !near(out[i].w, ref.w)) {
                std::cerr << "FAIL pixel " << i
                          << " mask=" << m
                          << " got (" << out[i].x << ", " << out[i].y
                          << ", " << out[i].z << ", " << out[i].w << ")"
                          << " expected (" << ref.x << ", " << ref.y
                          << ", " << ref.z << ", " << ref.w << ")\n";
                ++errors;
            }
        }

        if (errors == 0) std::cout << "lama_maskblend: PASS\n";
        else             std::cout << "lama_maskblend: FAIL (" << errors << ")\n";
    }

    return 0;
}
