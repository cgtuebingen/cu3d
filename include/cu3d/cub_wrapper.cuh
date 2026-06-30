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

#ifndef CU3D_CUB_WRAPPER_CUH
#define CU3D_CUB_WRAPPER_CUH

#include <cu3d/utils.cuh>
#include <cu3d/gpu_structs.cuh>

#include <cub/cub.cuh>

#include <cstddef>

namespace cu3d {

template<typename T>
GPUArray<T> deviceReduceSum(const GPUArray<T>& input) {
    GPUArray<T> result(1, input.stream);

    CHECK_LE(input.size, std::numeric_limits<int>::max());

    std::byte* d_cub_temp_storage = nullptr;
    size_t cub_temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Sum(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaMallocAsync(&d_cub_temp_storage, cub_temp_storage_bytes, input.stream));
    CHECK_CUDA(cub::DeviceReduce::Sum(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaFreeAsync(d_cub_temp_storage, input.stream));

    return result;
}

template<typename T>
GPUArray<T> deviceReduceMax(const GPUArray<T>& input) {
    GPUArray<T> result(1, input.stream);

    CHECK_LE(input.size, std::numeric_limits<int>::max());

    std::byte* d_cub_temp_storage = nullptr;
    size_t cub_temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Max(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaMallocAsync(&d_cub_temp_storage, cub_temp_storage_bytes, input.stream));
    CHECK_CUDA(cub::DeviceReduce::Max(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaFreeAsync(d_cub_temp_storage, input.stream));

    return result;
}

template<typename T>
GPUArray<T> deviceScanInclusiveSum(const GPUArray<T>& input) {
    GPUArray<T> result(input.size, input.stream);

    CHECK_LE(input.size, std::numeric_limits<int>::max());

    std::byte* d_cub_temp_storage = nullptr;
    size_t cub_temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaMallocAsync(&d_cub_temp_storage, cub_temp_storage_bytes, input.stream));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(d_cub_temp_storage, cub_temp_storage_bytes, static_cast<const T*>(input), static_cast<T*>(result), input.size, input.stream));
    CHECK_CUDA(cudaFreeAsync(d_cub_temp_storage, input.stream));

    return result;
}

}

#endif
