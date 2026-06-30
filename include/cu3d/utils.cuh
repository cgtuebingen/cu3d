/*
Copyright 2026 Computer Graphics University of Tuebingen.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#ifndef CU3D_UTILS_CUH
#define CU3D_UTILS_CUH

#include <cstddef>
#include <memory>
#include <ostream>
#include <stdexcept>

#include <glog/logging.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <curand.h>

namespace cu3d {

#define CHECK_CUDA(ans) \
{ cudaAssert((ans), __FILE__, __LINE__); }
inline void cudaAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        if (abort)
            LOG(FATAL) << "CUDA assert: " << cudaGetErrorString(code) << " " << file << " " << line << "\n";
        else
            LOG(ERROR) << "CUDA assert: " << cudaGetErrorString(code) << " " << file << " " << line << "\n";
    }
}

#define CHECK_CURAND(ans) \
{ curandAssert((ans), __FILE__, __LINE__); }
inline void curandAssert(curandStatus_t code, const char* file, int line, bool abort = true) {
    if (code != CURAND_STATUS_SUCCESS) {
        if (abort)
            LOG(FATAL) << "cuRAND assert: " << code << " " << file << " " << line << "\n";
        else
            LOG(ERROR) << "cuRAND assert: " << code << " " << file << " " << line << "\n";
    }
}

struct CUDADeleter {
    cudaStream_t stream {};

    void operator()(void* cuda_ptr) {
        VLOG_IF(4, cuda_ptr) << "Freeing GPU memory.";
        CHECK_CUDA(cudaFreeAsync(cuda_ptr, stream));
    }
};
struct CUDAHostDeleter {
    void operator()(void* cuda_host_ptr) { CHECK_CUDA(cudaFreeHost(cuda_host_ptr)); }
};
struct CUDAStreamDeleter {
    void operator()(cudaStream_t cuda_stream) { if (cuda_stream) CHECK_CUDA(cudaStreamDestroy(cuda_stream)); }
};
struct CURandGeneratorDeleter {
    void operator()(curandGenerator_t curand_generator) { if (curand_generator) CHECK_CURAND(curandDestroyGenerator(curand_generator)); }
};

template <typename T>
using cuda_device_unique_ptr = std::unique_ptr<T, CUDADeleter>;

template <typename T>
using cuda_host_unique_ptr = std::unique_ptr<T, CUDAHostDeleter>;

using cuda_stream_unique_ptr = std::unique_ptr<CUstream_st, CUDAStreamDeleter>;

using curand_generator_unique_ptr = std::unique_ptr<curandGenerator_st, CURandGeneratorDeleter>;

struct MemorySize {
    size_t num_bytes;
};

inline std::ostream& operator<<(std::ostream& out, const MemorySize& size) {
    const size_t kiB = 1024UL;
    const size_t MiB = 1024UL*1024UL;
    const size_t GiB = 1024UL*1024UL*1024UL;
    const size_t TiB = 1024UL*1024UL*1024UL*1024UL;

    if (size.num_bytes < kiB)
        out << size.num_bytes << " B";
    else if (size.num_bytes < MiB)
        out << (size.num_bytes+kiB-1)/kiB << " kiB";
    else if (size.num_bytes < GiB)
        out << (size.num_bytes+MiB-1)/MiB << " MiB";
    else if (size.num_bytes < TiB)
        out << (size.num_bytes+GiB-1)/GiB << " GiB";
    else
        out << (size.num_bytes+TiB-1)/TiB << " TiB";

    return out;
}

template <typename T=std::byte>
[[nodiscard]] T* cudaMallocAsyncChecked(const size_t size, cudaStream_t stream) {
    if (!size)
        return nullptr;

    CHECK_CUDA(cudaPeekAtLastError());
    T* placeholder;
    VLOG(4) << "Allocating " << MemorySize{size} << " of GPU memory.";
    const cudaError_t result = cudaMallocAsync(&placeholder, size, stream);
    // NOTE: due to the asynchronous nature, this will most likely not fail here, but during some later CUDA call.
    if (result != cudaSuccess)
        throw std::runtime_error("Failed to allocate GPU memory: "+std::string{cudaGetErrorString(result)});
    return placeholder;
}
template <typename T=std::byte>
[[nodiscard]] T* cudaMallocHostChecked(const size_t size, const unsigned int flags = 0) {
    if (!size)
        return nullptr;

    CHECK_CUDA(cudaPeekAtLastError());
    T* placeholder;
    VLOG(4) << "Allocating " << MemorySize{size} << " of pinned CPU memory.";
    const cudaError_t result = cudaMallocHost(&placeholder, size, flags);
    if (result != cudaSuccess)
        throw std::runtime_error("Failed to allocate pinned CPU memory: "+std::string{cudaGetErrorString(result)});
    return placeholder;
}

[[nodiscard]] inline cudaStream_t cudaStreamCreateChecked() {
    cudaStream_t new_stream;
    CHECK_CUDA(cudaStreamCreate(&new_stream));
    return new_stream;
}

}

#endif
