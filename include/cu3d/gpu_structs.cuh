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

#ifndef CU3D_GPU_STRUCTS_CUH
#define CU3D_GPU_STRUCTS_CUH

#include <cu3d/utils.cuh>
#include <cu3d/basic_structs.h>

#include <cassert>
#include <cstdint>
#include <cstddef>

#include <span>
#include <vector>
#include <type_traits>

namespace cu3d {


template <typename T>
concept TriviallyCopyable = std::is_trivially_copyable_v<T>;

template <TriviallyCopyable T>
struct GPUArray {
    size_t size {};
    cudaStream_t stream {};
    cuda_device_unique_ptr<T> data{cudaMallocAsyncChecked<T>(size_bytes(), stream), {stream}};

    size_t size_bytes() const {
        return size*sizeof(T);
    }

    GPUArray() = default;
    GPUArray(GPUArray&&) noexcept = default;
    GPUArray& operator=(GPUArray&& other) noexcept = default;
    ~GPUArray() = default;

    GPUArray(size_t size, cudaStream_t stream) : size{size}, stream{stream} {}
    GPUArray(std::span<const T> data, cudaStream_t stream) : GPUArray{data.size(), stream} {
        VLOG(3) << "GPUArray copied from span.";
        CHECK_CUDA(cudaMemcpyAsync(this->data.get(), data.data(), size_bytes(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    GPUArray(const std::vector<T>& data, cudaStream_t stream) : GPUArray{std::span<const T>{data.data(), data.size()}, stream} {}
    GPUArray(const GPUArray& other) : size{other.size}, stream{other.stream} {
        VLOG(3) << "GPUArray copy-constructed from GPUArray.";
        CHECK_CUDA(cudaMemcpyAsync(this->data.get(), other.data.get(), size_bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    GPUArray& operator=(const GPUArray& other) {
        if (size != other.size || stream != other.stream) {
            size = other.size;
            data.reset(nullptr);
            stream = other.stream;
            data.reset(cudaMallocAsyncChecked<T>(size_bytes(), stream), {stream});
        }
        VLOG(3) << "GPUArray copy-assigned from GPUArray.";
        CHECK_CUDA(cudaMemcpyAsync(data.get(), other.data.get(), size_bytes(), cudaMemcpyDeviceToDevice, stream));
        return *this;
    }

    operator std::vector<T>() const {
        std::vector<T> result(size);
        CHECK_CUDA(cudaMemcpyAsync(result.data(), data.get(), size_bytes(), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return result;
    }

    struct ConstReference {
        const T* data;
        size_t num_elements;
    };
    struct Reference {
        T* data;
        size_t num_elements;
        operator ConstReference() const {
            return ConstReference {
                data,
                num_elements
            };
        }
    };

    operator ConstReference() const {
        return ConstReference {
            data.get(),
            size
        };
    }
    operator Reference() {
        return Reference {
            data.get(),
            size
        };
    }

    operator const T*() const {
        return data.get();
    }
    operator T*() {
        return data.get();
    }

    T item() const {
        T result;
        CHECK_EQ(size, 1);
        CHECK_CUDA(cudaMemcpyAsync(&result, data.get(), sizeof(T), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return result;
    }

    std::enable_if_t<std::is_trivially_copyable_v<T>> setZero() {
        CHECK_CUDA(cudaMemsetAsync(data.get(), 0, size_bytes(), stream));
    }

    void syncTo(const cudaStream_t other_stream) const {
        if (stream != other_stream)
            CHECK_CUDA(cudaStreamSynchronize(stream));
    }
};

struct Shape3D {
    size_t x {};
    size_t y {};
    size_t z {};

    bool operator<=>(const Shape3D& other) const = default;
};

inline std::ostream& operator<<(std::ostream& os, const Shape3D& shape) {
    os << "(" << shape.x << "," << shape.y << "," << shape.z << ")";
    return os;
}

template <TriviallyCopyable T>
struct GPU3DGrid {
    Shape3D shape;
    cudaStream_t stream {};
    cuda_device_unique_ptr<T> data{cudaMallocAsyncChecked<T>(size_bytes(), stream), {stream}};

    size_t size_bytes() const {
        return shape.x*shape.y*shape.z*sizeof(T);
    }

    GPU3DGrid() = default;
    GPU3DGrid(GPU3DGrid&&) noexcept = default;
    GPU3DGrid& operator=(GPU3DGrid&& other) noexcept = default;
    ~GPU3DGrid() = default;

    GPU3DGrid(Shape3D shape, cudaStream_t stream) : shape{shape}, stream{stream} {}
    GPU3DGrid(std::span<const T> data, Shape3D shape, cudaStream_t stream) : GPU3DGrid{shape, stream} {
        CHECK_EQ(data.size(), shape.x*shape.y*shape.z);
        CHECK_CUDA(cudaMemcpyAsync(this->data.get(), data.data(), size_bytes(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    GPU3DGrid(const std::span<T> data, Shape3D shape) : GPU3DGrid{std::span<const T>{data}, shape} {}
    GPU3DGrid(const std::vector<T>& data, Shape3D shape) : GPU3DGrid{std::span<const T>{data.data(), data.size()}, shape} {}
    GPU3DGrid(const GPU3DGrid& other) : shape{other.shape}, stream{other.stream} {
        CHECK_CUDA(cudaMemcpyAsync(this->data.get(), other.data.get(), size_bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    GPU3DGrid& operator=(const GPU3DGrid& other) {
        if (size_bytes() != other.size_bytes() || stream != other.stream) {
            shape = other.shape;
            data.reset(nullptr);
            stream = other.stream;
            data.reset(cudaMallocAsyncChecked<T>(size_bytes(), stream), {stream});
        }
        else
            shape = other.shape;
        CHECK_CUDA(cudaMemcpyAsync(data.get(), other.data(), size_bytes(), cudaMemcpyDeviceToDevice, stream));
    }

    operator std::vector<T>() const {
        std::vector<T> result(shape.x*shape.y*shape.z);
        CHECK_CUDA(cudaMemcpyAsync(result.data(), data.get(), size_bytes(), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return result;
    }

    struct ConstReference {
        const T* data;
        Shape3D shape;
    };
    struct Reference {
        T* data;
        Shape3D shape;
        operator ConstReference() const {
            return ConstReference {
                data,
                shape
            };
        }
    };

    operator ConstReference() const {
        return ConstReference {
            data.get(),
            shape
        };
    }
    operator Reference() {
        return Reference {
            data.get(),
            shape
        };
    }

    operator const T*() const {
        return data.get();
    }
    operator T*() {
        return data.get();
    }

    std::enable_if_t<std::is_trivially_copyable_v<T>> setZero() {
        CHECK_CUDA(cudaMemsetAsync(data.get(), 0, size_bytes(), stream));
    }

    void syncTo(const cudaStream_t other_stream) const {
        if (stream != other_stream)
            CHECK_CUDA(cudaStreamSynchronize(stream));
    }
};

using GPUByteData = GPUArray<std::byte>;
using GPUFloatData = GPUArray<float>;
using GPUIntData = GPUArray<int32_t>;
using GPUUIntData = GPUArray<uint32_t>;
using GPUPointData = GPUArray<Point3D>;
using GPUVectorData = GPUArray<Vector3D>;
using GPUNormalData = GPUArray<Normal3D>;
using GPUTriangleData = GPUArray<Triangle>;
using GPUFloatVoxelGrid = GPU3DGrid<float>;

struct GPUAABB {
    GPUPointData min;
    GPUPointData max;

    struct ConstReference {
        GPUPointData::ConstReference min;
        GPUPointData::ConstReference max;
    };
    struct Reference {
        GPUPointData::Reference min;
        GPUPointData::Reference max;
        operator ConstReference() const {
            return ConstReference {
                min,
                max
            };
        }
    };

    operator ConstReference() const {
        return ConstReference {
            min,
            max
        };
    }
    operator Reference() {
        return Reference {
            min,
            max
        };
    }
};

struct GPUNearestNeighbor {
    GPUUIntData index;
    GPUFloatData distance;
    GPUFloatData squaredDistance;

    struct ConstReference {
        const uint32_t* index;
        const float* distance;
        const float* squaredDistance;
        size_t num_neighbors;
    };
    struct Reference {
        uint32_t* index;
        float* distance;
        float* squaredDistance;
        size_t num_neighbors;

        operator ConstReference() const {
            return ConstReference {
                index,
                distance,
                squaredDistance,
                num_neighbors
            };
        }
    };

    operator ConstReference() const {
        assert(index.size == distance.size);
        return ConstReference{
            index,
            distance,
            squaredDistance,
            index.size
        };
    }
    operator Reference() {
        assert(index.size == distance.size);
        return Reference{
            index,
            distance,
            squaredDistance,
            index.size
        };
    }
};

struct GPUSDF {
    GPUFloatVoxelGrid signedDistances;
    GPUFloatVoxelGrid dotProducts;

    struct ConstReference {
        GPUFloatVoxelGrid::ConstReference signedDistances;
        GPUFloatVoxelGrid::ConstReference dotProducts;
    };
    struct Reference {
        GPUFloatVoxelGrid::Reference signedDistances;
        GPUFloatVoxelGrid::Reference dotProducts;
        operator ConstReference() const {
            return ConstReference {
                signedDistances,
                dotProducts
            };
        }
    };

    operator ConstReference() const {
        return ConstReference {
            signedDistances,
            dotProducts
        };
    }
    operator Reference() {
        return Reference {
            signedDistances,
            dotProducts
        };
    }

    using Tuple = std::tuple<GPUFloatVoxelGrid, GPUFloatVoxelGrid>;

    operator Tuple() && {
        return {std::move(signedDistances), std::move(dotProducts)};
    }
};

struct GPUMesh;
struct GPUPointCloud;

struct PRNG;

}

#endif
