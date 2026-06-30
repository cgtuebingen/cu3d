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

#include <cu3d/metrics.cuh>

#include <cu3d/cub_wrapper.cuh>
#include <cu3d/device_inline.cuh>
#include <cu3d/gpu_structs.cuh>
#include <cu3d/point_cloud.cuh>

#include <glog/logging.h>

using namespace cu3d;

float Metrics::evaluateUnidirectionalHausdorff(const GPUNearestNeighbor& nnResult) {
    return deviceReduceMax(nnResult.distance).item();
}

float Metrics::evaluateUnidirectionalL2Chamfer(const GPUNearestNeighbor& nnResult) {
    const float sum = deviceReduceSum(nnResult.squaredDistance).item();
    return sum/static_cast<float>(nnResult.squaredDistance.size);
}

float Metrics::evaluateUnidirectionalL1Chamfer(const GPUNearestNeighbor& nnResult) {
    const float sum = deviceReduceSum(nnResult.distance).item();
    return sum/static_cast<float>(nnResult.distance.size);
    // NOTE: L1 Chamfer would usually still divide this by 2, but 3DShape2VecSet's code does not
}

__global__ void cu3dIsBelowThreshold(GPUFloatData::ConstReference data, float max, GPUUIntData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < data.num_elements) {
        result.data[tid] = data.data[tid] < max ? 1 : 0;
    }
}

GPUUIntData isBelowThreshold(const GPUFloatData& data, float max) {
    const size_t numValues = data.size;

    GPUUIntData result = GPUUIntData(numValues, data.stream);

    const KernelSize sizes = getKernelSize(numValues);
    cu3dIsBelowThreshold<<<sizes.gridDim, sizes.blockDim, 0, data.stream>>>(data, max, result);

    return result;
}

float Metrics::evaluateCompleteness(const GPUNearestNeighbor& nnResult, float threshold) {
    const GPUUIntData belowThreshold = isBelowThreshold(nnResult.distance, threshold);
    const uint32_t sum = deviceReduceSum(belowThreshold).item();

    return static_cast<float>(sum)/static_cast<float>(nnResult.distance.size);
}

__global__ void cu3dFetchIndexedNormals(GPUNormalData::ConstReference normals, GPUUIntData::ConstReference indices, GPUNormalData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < indices.num_elements) {
        result.data[tid] = normals.data[indices.data[tid]];
    }
}

__global__ void cu3dComputeNormalAbsDotProduct(GPUNormalData::ConstReference a, GPUNormalData::ConstReference b, GPUFloatData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < a.num_elements) {
        result.data[tid] = abs(dot(a.data[tid], b.data[tid]));
    }
}

std::tuple<float, float> Metrics::evaluateNormalConsistency(const GPUPointCloud& source, const GPUPointCloud& target, float threshold, const GPUNearestNeighbor& nnResult) {
    const size_t numElements = nnResult.index.size;

    const cudaStream_t stream = source.normals.stream;
    target.normals.syncTo(stream);
    nnResult.index.syncTo(stream);

    GPUNormalData closestNormals(numElements, stream);

    const KernelSize sizes = getKernelSize(numElements);
    cu3dFetchIndexedNormals<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(target.normals, nnResult.index, closestNormals);

    GPUFloatData absDotProducts(numElements, stream);
    cu3dComputeNormalAbsDotProduct<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(source.normals, closestNormals, absDotProducts);

    const float sumDotProducts = deviceReduceSum(absDotProducts).item();

    const float nc = sumDotProducts/static_cast<float>(numElements);

    GPUUIntData inaccurateNormals = isBelowThreshold(absDotProducts, threshold);
    const uint32_t numInaccurateNormals = deviceReduceSum(inaccurateNormals).item();

    const float in = static_cast<float>(numInaccurateNormals)/static_cast<float>(numElements);

    return {nc, in};
}

float Metrics::evaluateUnidirectionalHausdorff(GPUPointCloud& source, GPUPointCloud& target) {
    return evaluateUnidirectionalHausdorff(source.findNearestNeighbors(target));
}

float Metrics::evaluateUnidirectionalL2Chamfer(GPUPointCloud& source, GPUPointCloud& target) {
    return evaluateUnidirectionalL2Chamfer(source.findNearestNeighbors(target));
}

float Metrics::evaluateUnidirectionalL1Chamfer(GPUPointCloud& source, GPUPointCloud& target) {
    return evaluateUnidirectionalL1Chamfer(source.findNearestNeighbors(target));
}

float Metrics::evaluateCompleteness(GPUPointCloud& source, GPUPointCloud& target, float threshold) {
    return evaluateCompleteness(source.findNearestNeighbors(target), threshold);
}

float Metrics::evaluateFScore(GPUPointCloud& pred, GPUPointCloud& gt, float threshold) {
    return evaluateFScore(gt.findNearestNeighbors(pred), pred.findNearestNeighbors(gt), threshold);
}

std::tuple<float, float> Metrics::evaluateNormalConsistency(GPUPointCloud& source, GPUPointCloud& target, float threshold) {
    return evaluateNormalConsistency(source, target, threshold, source.findNearestNeighbors(target));
}

__global__ void cu3dComputeIntersectionAndUnion(GPUFloatVoxelGrid::ConstReference a, GPUFloatVoxelGrid::ConstReference b,
                                                GPUUIntData::Reference shapeIntersection, GPUUIntData::Reference shapeUnion) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < shapeIntersection.num_elements) {
        shapeIntersection.data[tid] = a.data[tid] > 0.0f && b.data[tid] > 0.0f;
        shapeUnion.data[tid] = a.data[tid] > 0.0f || b.data[tid] > 0.0f;
    }
}

std::tuple<float, float> Metrics::evaluateIOUAndF1(const GPUFloatVoxelGrid& a, const GPUFloatVoxelGrid& b) {
    if (a.shape != b.shape)
        throw std::runtime_error("Voxel shape mismatch!");

    const cudaStream_t stream = a.stream;
    b.syncTo(stream);

    const size_t numElements = a.shape.x*a.shape.y*a.shape.z;

    GPUUIntData shapeIntersection{numElements, stream};
    GPUUIntData shapeUnion{numElements, stream};

    const KernelSize sizes = getKernelSize(numElements);
    cu3dComputeIntersectionAndUnion<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(a, b, shapeIntersection, shapeUnion);

    const uint32_t numIntersect = deviceReduceSum(shapeIntersection).item();
    const uint32_t numUnion = deviceReduceSum(shapeUnion).item();

    const float iou = static_cast<float>(numIntersect)/static_cast<float>(numUnion);
    const float f1 = static_cast<float>(2*numIntersect)/static_cast<float>(numIntersect+numUnion);

    return {iou, f1};
}
