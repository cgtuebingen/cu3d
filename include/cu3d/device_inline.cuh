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

#ifndef CU3D_DEVICE_INLINE_CUH
#define CU3D_DEVICE_INLINE_CUH

#include <cu3d/basic_structs.h>

#include <stdexcept>
#include <type_traits>

#include <glog/logging.h>

namespace cu3d {

struct KernelSize {
    dim3 gridDim;
    dim3 blockDim;
};

inline KernelSize getKernelSize(size_t numElements, uint32_t blockSize = 256) {
    if (!numElements)
        throw std::runtime_error("Tried to run a kernel with 0 threads.");

    uint32_t gridSize = (numElements+blockSize-1)/blockSize;
    return KernelSize {
        gridSize,
        blockSize
    };
}

inline KernelSize get3DKernelSize(size_t numElementsPerDim, uint32_t blockSizePerDim = 4) {
    uint32_t gridSize = (numElementsPerDim+blockSizePerDim-1)/blockSizePerDim;
    return KernelSize {
        {gridSize, gridSize, gridSize},
        {blockSizePerDim, blockSizePerDim, blockSizePerDim}
    };
}

template <typename T>
concept Any3D = std::is_same_v<T, Point3D> || std::is_same_v<T, Vector3D> || std::is_same_v<T, Normal3D>;

template <typename T>
concept PointVec3D = std::is_same_v<T, Point3D> || std::is_same_v<T, Vector3D>;

template <typename T>
concept VecNorm3D = std::is_same_v<T, Vector3D> || std::is_same_v<T, Normal3D>;


template<Any3D T1, Any3D T2>
__device__ __forceinline__ T1 operator+(T1 a, T2 b) {
    return T1{a.x+b.x, a.y+b.y, a.z+b.z};
}

__device__ __forceinline__ Vector3D operator-(Point3D a, Point3D b) {
    return Vector3D{a.x-b.x, a.y-b.y, a.z-b.z};
}

__device__ __forceinline__ Vector3D cross(Vector3D a, Vector3D b) {
    return Vector3D{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template<VecNorm3D T1, VecNorm3D T2>
__device__ __forceinline__ float dot(T1 a, T2 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}

template<VecNorm3D T>
__device__ __forceinline__ float squaredNorm(T x) {
    return x.x*x.x+x.y*x.y+x.z*x.z;
}

template<VecNorm3D T>
__device__ __forceinline__ float norm(T x) {
    return sqrt(squaredNorm(x));
}

template <Any3D T>
__device__ __forceinline__ T operator*(T a, float b) {
    return T{a.x*b, a.y*b, a.z*b};
}

template <Any3D T>
__device__ __forceinline__ T& operator*=(T& a, float b) {
    a.x *= b;
    a.y *= b;
    a.z *= b;
    return a;
}

__device__ __forceinline__ float squaredDistance(Point3D a, Point3D b) {
    return squaredNorm(a-b);
}

}

#endif
