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

#include <cu3d/point_cloud.cuh>

#include <cu3d/device_inline.cuh>
#include <cu3d/kd_tree.cuh>
#include <cu3d/gpu_structs.cuh>

#include <stdexcept>
#include <limits>

#include <glog/logging.h>

using namespace cu3d;

static constexpr uint32_t FULL_MASK = 0xFFFFFFFFU;

void GPUPointCloud::buildNearestNeighborIndex() {
    if (!!nn_index)
        return;

    if (!vertices.size)
        throw std::runtime_error("Cannot compute point cloud index. Point Cloud contains no points!");

    nn_index = GPUPointCloud::NearestNeighborIndex::buildKDTree(vertices);
}


__global__ void cu3dBruteForceNearestNeighbor(GPUPointCloud::ConstReference from, GPUPointCloud::ConstReference to, GPUNearestNeighbor::Reference nn) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < from.num_vertices) {
        const Point3D a = from.vertices[tid];

        float closestSqDistance = std::numeric_limits<float>::infinity();
        uint32_t closestId = -1U;

        for (uint32_t i=0; i<to.num_vertices; ++i) {
            const Point3D b = to.vertices[i];

            const float sqDist = squaredDistance(a, b);

            if (sqDist < closestSqDistance) {
                closestSqDistance = sqDist;
                closestId = i;
            }
        }

        nn.index[tid] = closestId;
        nn.squaredDistance[tid] = closestSqDistance;
        nn.distance[tid] = sqrt(closestSqDistance);
    }
}

GPUNearestNeighbor GPUPointCloud::findNearestNeighborsBruteForce(const GPUPointCloud& target) const {
    const size_t numPoints = vertices.size;
    const cudaStream_t stream = vertices.stream;

    GPUNearestNeighbor result {
        .index{numPoints, stream},
        .distance{numPoints, stream},
        .squaredDistance{numPoints, stream}
    };

    const KernelSize sizes = getKernelSize(numPoints);
    cu3dBruteForceNearestNeighbor<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this, target, result);

    return result;
}

__global__ void cu3dGatherUInts(GPUUIntData::ConstReference data, GPUUIntData::ConstReference indirectionIndices, GPUUIntData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < result.num_elements) {
        result.data[tid] = data.data[indirectionIndices.data[tid]];
    }
}

__global__ void cu3dGatherPoints(GPUPointData::ConstReference points, GPUUIntData::ConstReference indirectionIndices, GPUPointData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < result.num_elements) {
        result.data[tid] = points.data[indirectionIndices.data[tid]];
    }
}

__global__ void cu3dGatherNormals(GPUNormalData::ConstReference normals, GPUUIntData::ConstReference indirectionIndices, GPUNormalData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < result.num_elements) {
        result.data[tid] = normals.data[indirectionIndices.data[tid]];
    }
}

__global__ void cu3dKDNearestNeighbor(GPUPointCloud::ConstReference from, GPUUIntData::ConstReference fromIndirectionIndices, GPUPointData::ConstReference to, GPUPointCloud::NearestNeighborIndex::ConstReference toIndex, GPUNearestNeighbor::Reference nn) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < from.num_vertices) {
        const uint32_t pointIdx = fromIndirectionIndices.data[tid];
        const Point3D a = from.vertices[pointIdx];

        float closestSqDistance = std::numeric_limits<float>::infinity();
        uint32_t closestId = -1U;

        uint32_t currentNode = 0;
        uint32_t previousNode = 0;

        int32_t currentDepth = 0;

        while (true) {
            while (currentDepth < GPUPointCloud::NearestNeighborIndex::maxDepth) {
                // traverse down to leaf node
                const float currentSplitPlane = toIndex.kdSplitPlanes[currentNode];
                float signedDistToSplit;
                if (currentDepth%3 == 0)
                    signedDistToSplit = a.x-currentSplitPlane;
                else if (currentDepth%3 == 1)
                    signedDistToSplit = a.y-currentSplitPlane;
                else
                    signedDistToSplit = a.z-currentSplitPlane;

                const bool leftFirst = signedDistToSplit < 0.0f;

                const uint32_t left = currentNode*2+1;
                const uint32_t right = currentNode*2+2;

                // jointly traverse the tree within a warp
                const bool leftFirstVote = __any_sync(FULL_MASK, leftFirst);

                const uint32_t preferred = leftFirstVote ? left : right;
                const uint32_t alternative = leftFirstVote ? right : left;

                const bool wasPreferred = previousNode == preferred;
                const bool wasAlternative = previousNode == alternative;
                const bool skipAlternative = (leftFirst == leftFirstVote && closestSqDistance < signedDistToSplit*signedDistToSplit);

                // jointly traverse the tree within a warp
                const bool skipAlternativeVote = __all_sync(FULL_MASK, skipAlternative);
                const bool goUp = wasAlternative || (wasPreferred && skipAlternativeVote);

                previousNode = currentNode;

                if (goUp) {
                    // already explored both child nodes
                    if (currentDepth == 0) {
                        nn.index[pointIdx] = closestId;
                        nn.squaredDistance[pointIdx] = closestSqDistance;
                        nn.distance[pointIdx] = sqrt(closestSqDistance);
                        return;
                    }

                    // traverse up
                    currentNode = (previousNode-1)/2;
                    --currentDepth;
                }
                else {
                    // continue with alternative node if relevant
                    // otherwise, continue with preferred node
                    currentNode = wasPreferred ? alternative : preferred;
                    ++currentDepth;
                }
            }

            //if (currentDepth == GPUPointCloud::NearestNeighborIndex::maxDepth)
            {
                // explore leaf node
                const uint32_t begin = toIndex.segmentOffsets[currentNode];
                const uint32_t end = toIndex.segmentOffsets[currentNode+1];

                for (uint32_t i=begin; i<end; ++i) {
                    const Point3D& b = to.data[i];

                    const float sqDist = squaredDistance(a, b);

                    if (sqDist < closestSqDistance) {
                        closestSqDistance = sqDist;
                        closestId = i;
                    }
                }

                // traverse up
                previousNode = currentNode;
                currentNode = (currentNode-1)/2;
                --currentDepth;
            }
        }
    }
}

GPUNearestNeighbor GPUPointCloud::findNearestNeighbors(GPUPointCloud& target) {
    if (!vertices.size)
        throw std::runtime_error("Cannot find nearest neighbors. Point cloud contains no points!");
    if (!target.vertices.size)
        throw std::runtime_error("Cannot find nearest neighbors. Target point cloud contains no points!");

    CHECK_EQ(vertices.stream, normals.stream);
    CHECK_EQ(target.vertices.stream, target.normals.stream);

    const cudaStream_t stream = vertices.stream;
    target.vertices.syncTo(stream);

    buildNearestNeighborIndex();
    target.buildNearestNeighborIndex();

    const size_t numPoints = vertices.size;

    GPUNearestNeighbor result {
        .index{numPoints, stream},
        .distance{numPoints, stream},
        .squaredDistance{numPoints, stream}
    };


    GPUPointData sortedVertices{target.vertices.size, stream};
    GPUUIntData originalIndices{numPoints, stream};

    {
        VLOG(3) << "Sorting point cloud based on kd-tree...";
        const KernelSize sizesPoints = getKernelSize(target.vertices.size);
        cu3dGatherPoints<<<sizesPoints.gridDim, sizesPoints.blockDim, 0, stream>>>(target.vertices, target.nn_index.indirectionIDs, sortedVertices);
    }

    {
        VLOG(3) << "Searching for nearest neighbors (with kd-tree)...";
        const KernelSize sizes = getKernelSize(numPoints, 32);
        cu3dKDNearestNeighbor<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this, nn_index.indirectionIDs, sortedVertices, target.nn_index, result);
    }

    {
        VLOG(3) << "Retrieving original point cloud indices...";
        const KernelSize sizes = getKernelSize(numPoints);
        cu3dGatherUInts<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(target.nn_index.indirectionIDs, result.index, originalIndices);
        result.index = std::move(originalIndices);
    }

    return result;
}

extern template struct cu3d::GPUKDTree<GPUPointCloud::NearestNeighborIndex::maxDepth>;
