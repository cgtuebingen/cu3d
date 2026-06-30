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

#include <cu3d/kd_tree.cuh>

#include <cu3d/cub_wrapper.cuh>
#include <cu3d/device_inline.cuh>

#include <stdexcept>

#include <glog/logging.h>

#include <cub/cub.cuh>

using namespace cu3d;

__global__ void cu3dInitSegmentOffsets(GPUIntData::Reference segmentOffsets, int32_t numPoints) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < segmentOffsets.num_elements) {
        segmentOffsets.data[tid] = tid ? numPoints : 0;
    }
}

__global__ void cu3dInitIndirectionIndices(GPUUIntData::Reference indirectionIndices) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < indirectionIndices.num_elements) {
        indirectionIndices.data[tid] = tid;
    }
}

__global__ void cu3dExtractXIndirect(GPUPointData::ConstReference points, GPUUIntData::ConstReference indirectionIndices, GPUFloatData::Reference x) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < points.num_elements) {
        x.data[tid] = points.data[indirectionIndices.data[tid]].x;
    }
}

__global__ void cu3dExtractYIndirect(GPUPointData::ConstReference points, GPUUIntData::ConstReference indirectionIndices, GPUFloatData::Reference y) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < points.num_elements) {
        y.data[tid] = points.data[indirectionIndices.data[tid]].y;
    }
}

__global__ void cu3dExtractZIndirect(GPUPointData::ConstReference points, GPUUIntData::ConstReference indirectionIndices, GPUFloatData::Reference z) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < points.num_elements) {
        z.data[tid] = points.data[indirectionIndices.data[tid]].z;
    }
}

__global__ void cu3dSetSplitPlanes(GPUFloatData::ConstReference partSums, GPUIntData::ConstReference segmentOffsets, GPUFloatData::Reference splitPlanes, uint32_t depth) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    const uint32_t num_active = 1<<depth;
    if (tid < num_active) {
        const uint32_t start = num_active-1;

        const int32_t begin = segmentOffsets.data[start+tid];
        const int32_t end = (tid+1 == num_active) ? segmentOffsets.data[segmentOffsets.num_elements-1] : segmentOffsets.data[start+tid+1];
        const int32_t num_elements = end-begin;

        const float mean = num_elements ? partSums.data[tid]/static_cast<float>(num_elements) : 0.0f;

        splitPlanes.data[start+tid] = mean;
    }
}

__global__ void cu3dCompareWithSplitPlane(GPUFloatData::ConstReference positions, GPUFloatData::ConstReference splitPlanes, GPUUIntData::ConstReference oldPartitions, GPUUIntData::Reference partitions, GPUIntData::ConstReference segmentOffsets, uint32_t depth) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < positions.num_elements) {
        const float pos = positions.data[tid];
        const uint32_t oldPartition = oldPartitions.data[tid];

        bool left = pos < splitPlanes.data[oldPartition];
        partitions.data[tid] = oldPartition*2 + (left ? 1 : 2);
    }
}

__global__ void cu3dUpdateSegmentOffsets(GPUUIntData::ConstReference partitions, GPUIntData::Reference segmentOffsets, uint32_t depth) {
    // one thread per point
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    // number of tree nodes in the next layer
    const uint32_t num_active = 1<<(depth+1);
    // start of the next tree layer
    const uint32_t start = num_active-1;

    if (tid < partitions.num_elements) {
        // get the following partition for the previous point (or start of the next layer)
        const uint32_t prevSegmentPlus1 = tid == 0 ? start : partitions.data[tid-1]+1;
        // get the partition of the current point
        const uint32_t ownSegment = partitions.data[tid];

        // if partitions.data[tid-1] == partitions.data[tid], then prevSegmentPlus1 > ownSegment
        // ==> same partition, nothing happens.
        // otherwise, enter the start of the new partition into all intermediate partitions.

        for (uint32_t i=prevSegmentPlus1; i<=ownSegment; ++i)
            segmentOffsets.data[i] = static_cast<int32_t>(tid);
    }
}

template<uint32_t MAX_DEPTH>
GPUKDTree<MAX_DEPTH> GPUKDTree<MAX_DEPTH>::buildKDTree(const GPUPointData& points) {
    VLOG(3) << "Building kd-tree...";

    const size_t numPoints = points.size;
    const cudaStream_t stream = points.stream;

    if (!numPoints)
        throw std::runtime_error("Cannot build a kd-tree for 0 points!");

    GPUKDTree<MAX_DEPTH> result {
        .kdSplitPlanes = GPUFloatData{GPUKDTree<MAX_DEPTH>::numNodes, stream},
        .segmentOffsets = GPUIntData{GPUKDTree<MAX_DEPTH>::numSegmentOffsets, stream},
        .indirectionIDs = GPUUIntData{numPoints, stream}
    };

    GPUFloatData tempPositions{numPoints, stream};
    GPUUIntData partitionsOld{numPoints, stream};
    GPUUIntData partitionsNew{numPoints, stream};
    GPUUIntData oldIndirectionIds{numPoints, stream};
    GPUFloatData sums{GPUKDTree<MAX_DEPTH>::numLastLayerNodes, stream};

    partitionsOld.setZero();

    const KernelSize sizesPoints = getKernelSize(numPoints);
    const KernelSize sizesSegments = getKernelSize(GPUKDTree<MAX_DEPTH>::numLastLayerNodes);
    const KernelSize sizesSegmentOffsets = getKernelSize(GPUKDTree<MAX_DEPTH>::numSegmentOffsets);

    cu3dInitSegmentOffsets<<<sizesSegmentOffsets.gridDim, sizesSegmentOffsets.blockDim, 0, stream>>>(result.segmentOffsets, static_cast<int32_t>(numPoints));
    cu3dInitIndirectionIndices<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(result.indirectionIDs);

    for (uint32_t depth=0; depth < GPUKDTree<MAX_DEPTH>::maxDepth; ++depth) {
        const uint32_t start = (1<<depth)-1;
        const int32_t currentNumSegments = 1<<depth;

        // fetch current dimension sorted by indirection indices
        switch (depth%3) {
            case 0:
                cu3dExtractXIndirect<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(points, result.indirectionIDs, tempPositions);
                break;
            case 1:
                cu3dExtractYIndirect<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(points, result.indirectionIDs, tempPositions);
                break;
            case 2:
                cu3dExtractZIndirect<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(points, result.indirectionIDs, tempPositions);
                break;
        }

        // determine split planes for this hierarchy level
        {
            std::byte* d_cub_temp_storage = nullptr;
            size_t cub_temp_storage_bytes = 0;
            CHECK_CUDA(cub::DeviceSegmentedReduce::Sum(d_cub_temp_storage, cub_temp_storage_bytes, tempPositions.data.get(), sums.data.get(), currentNumSegments, result.segmentOffsets.data.get()+start, result.segmentOffsets.data.get()+start+1, stream));
            CHECK_CUDA(cudaMallocAsync(&d_cub_temp_storage, cub_temp_storage_bytes, stream));
            CHECK_CUDA(cub::DeviceSegmentedReduce::Sum(d_cub_temp_storage, cub_temp_storage_bytes, tempPositions.data.get(), sums.data.get(), currentNumSegments, result.segmentOffsets.data.get()+start, result.segmentOffsets.data.get()+start+1, stream));
            CHECK_CUDA(cudaFreeAsync(d_cub_temp_storage, stream));

            cu3dSetSplitPlanes<<<sizesSegments.gridDim, sizesSegments.blockDim, 0, stream>>>(sums, result.segmentOffsets, result.kdSplitPlanes, depth);
        }


        cu3dCompareWithSplitPlane<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(tempPositions, result.kdSplitPlanes, partitionsOld, partitionsNew, result.segmentOffsets, depth);

        // partition the data
        {
            std::swap(oldIndirectionIds, result.indirectionIDs);

            std::byte* d_cub_temp_storage = nullptr;
            size_t cub_temp_storage_bytes = 0;
            CHECK_CUDA(cub::DeviceSegmentedSort::SortPairs(d_cub_temp_storage, cub_temp_storage_bytes, partitionsNew.data.get(), partitionsOld.data.get(), oldIndirectionIds.data.get(), result.indirectionIDs.data.get(), numPoints, currentNumSegments, result.segmentOffsets.data.get()+start, result.segmentOffsets.data.get()+start+1, stream));
            CHECK_CUDA(cudaMallocAsync(&d_cub_temp_storage, cub_temp_storage_bytes, stream));
            CHECK_CUDA(cub::DeviceSegmentedSort::SortPairs(d_cub_temp_storage, cub_temp_storage_bytes, partitionsNew.data.get(), partitionsOld.data.get(), oldIndirectionIds.data.get(), result.indirectionIDs.data.get(), numPoints, currentNumSegments, result.segmentOffsets.data.get()+start, result.segmentOffsets.data.get()+start+1, stream));
            CHECK_CUDA(cudaFreeAsync(d_cub_temp_storage, stream));
        }

        // update the segment boundaries

        cu3dUpdateSegmentOffsets<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(partitionsOld, result.segmentOffsets, depth);
    }

    VLOG(3) << "Done building kd-tree.";

    return result;
}

template struct cu3d::GPUKDTree<12>;
template struct cu3d::GPUKDTree<15>;
