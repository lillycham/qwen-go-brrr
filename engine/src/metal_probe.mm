#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const char* kBandwidthShaderSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void bw_read_sum(
    device const float4* src [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]],
    uint grid_size [[threads_per_grid]]
) {
    float4 acc = float4(0.0f);
    for (uint i = tid; i < n_vec4; i += grid_size) {
        acc += src[i];
    }
    float v = acc.x + acc.y + acc.z + acc.w;
    v = simd_sum(v);
    threadgroup float tg_sums[32];
    uint simd_lane = lid & 31;
    uint simd_id = lid >> 5;
    if (simd_lane == 0) {
        tg_sums[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint n_simds = (tpg + 31) >> 5;
        float total = (simd_lane < n_simds) ? tg_sums[simd_lane] : 0.0f;
        total = simd_sum(total);
        if (simd_lane == 0) {
            partial[gid] = total;
        }
    }
}
)MSL";

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "error: no Metal device found\n");
            return 1;
        }

        std::printf("=== Metal Device ===\n");
        std::printf("Name:                       %s\n", device.name.UTF8String);
        std::printf("Unified memory:             %s\n", device.hasUnifiedMemory ? "yes" : "no");
        std::printf("Recommended max working set: %.2f GiB (%llu bytes)\n",
                    double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0),
                    (unsigned long long)device.recommendedMaxWorkingSetSize);
        std::printf("Max buffer length:          %.2f GiB\n",
                    double(device.maxBufferLength) / (1024.0 * 1024.0 * 1024.0));
        std::printf("Max threadgroup memory:     %lu KiB\n",
                    (unsigned long)(device.maxThreadgroupMemoryLength / 1024));
        std::printf("Max threads/threadgroup:    %lu\n",
                    (unsigned long)device.maxThreadsPerThreadgroup.width);
        std::printf("Apple7 (M1):                %s\n",
                    [device supportsFamily:MTLGPUFamilyApple7] ? "yes" : "no");
        std::printf("Apple8 (M2):                %s\n",
                    [device supportsFamily:MTLGPUFamilyApple8] ? "yes" : "no");
        std::printf("Apple9 (M3/M4):             %s\n",
                    [device supportsFamily:MTLGPUFamilyApple9] ? "yes" : "no");

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }

        auto t0 = std::chrono::steady_clock::now();
        id<MTLLibrary> lib = [device newLibraryWithSource:@(kBandwidthShaderSrc)
                                                  options:opts
                                                    error:&err];
        auto t1 = std::chrono::steady_clock::now();
        if (!lib) {
            std::fprintf(stderr, "error: runtime shader compile failed: %s\n",
                         err.localizedDescription.UTF8String);
            return 1;
        }
        double compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("Runtime MSL compile:        OK (%.2f ms)\n", compile_ms);

        id<MTLFunction> fn = [lib newFunctionWithName:@"bw_read_sum"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "error: pipeline failed: %s\n",
                         err.localizedDescription.UTF8String);
            return 1;
        }
        std::printf("SIMD execution width:       %lu\n", (unsigned long)pso.threadExecutionWidth);
        std::printf("Max total threads/TG (PSO): %lu\n",
                    (unsigned long)pso.maxTotalThreadsPerThreadgroup);

        // Stream 512 MiB read-only float4 buffer to measure empirical Metal read bandwidth ceiling.
        constexpr size_t kBytes = 512ULL * 1024 * 1024;
        constexpr uint32_t kNumVec4 = uint32_t(kBytes / 16);
        constexpr uint32_t kThreadsPerTG = 256;
        constexpr uint32_t kNumTGs = 2048;

        id<MTLBuffer> src = [device newBufferWithLength:kBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> partial = [device newBufferWithLength:kNumTGs * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        float* ptr = static_cast<float*>(src.contents);
        for (size_t i = 0; i < kBytes / sizeof(float); ++i) {
            ptr[i] = 1.0f;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        uint32_t n_vec4 = kNumVec4;

        auto run_once = [&]() -> double {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:partial offset:0 atIndex:1];
            [enc setBytes:&n_vec4 length:sizeof(n_vec4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(kNumTGs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kThreadsPerTG, 1, 1)];
            [enc endEncoding];
            auto s = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            auto e = std::chrono::steady_clock::now();
            if (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime) {
                return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            }
            return std::chrono::duration<double, std::milli>(e - s).count();
        };

        // Warmup
        for (int i = 0; i < 3; ++i) run_once();

        constexpr int kIters = 15;
        double best_ms = 1e9;
        double sum_ms = 0.0;
        for (int i = 0; i < kIters; ++i) {
            double ms = run_once();
            if (ms < best_ms) best_ms = ms;
            sum_ms += ms;
        }
        double avg_ms = sum_ms / kIters;
        double gb = double(kBytes) / 1e9;
        double gib = double(kBytes) / (1024.0 * 1024.0 * 1024.0);

        float* out = static_cast<float*>(partial.contents);
        double total = 0.0;
        for (uint32_t i = 0; i < kNumTGs; ++i) total += out[i];

        std::printf("\n=== 512 MiB Read-Only Bandwidth Ceiling ===\n");
        std::printf("Checksum:                   %.0f (expected %zu)\n", total, kBytes / sizeof(float));
        std::printf("Best GPU time:              %.3f ms -> %.1f GB/s (%.1f GiB/s)\n",
                    best_ms, gb / (best_ms * 1e-3), gib / (best_ms * 1e-3));
        std::printf("Avg  GPU time:              %.3f ms -> %.1f GB/s (%.1f GiB/s)\n",
                    avg_ms, gb / (avg_ms * 1e-3), gib / (avg_ms * 1e-3));
        std::printf("Current allocated size:     %.1f MiB\n",
                    double(device.currentAllocatedSize) / (1024.0 * 1024.0));
    }
    return 0;
}
