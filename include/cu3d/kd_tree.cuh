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

#ifndef CU3D_KD_TREE_CUH
#define CU3D_KD_TREE_CUH

#include <cu3d/utils.cuh>
#include <cu3d/basic_structs.h>
#include <cu3d/gpu_structs.cuh>

#include <cstdint>

namespace cu3d {

template <uint32_t MAX_DEPTH>
struct GPUKDTree {
    // fixed kd-tree structure: split x,y,z, x,y,z, x,y,z then leaf node
    static constexpr uint32_t maxDepth{MAX_DEPTH};
    // total number of nodes in the tree
    static constexpr uint32_t numNodes{(1<<(maxDepth))-1};
    // number of nodes in the last inner layer
    static constexpr uint32_t numLastLayerNodes{1<<(maxDepth-1)};
    // total number of data partitions
    static constexpr uint32_t numDataPartitions{1<<maxDepth};
    static constexpr uint32_t numSegments{numNodes+numDataPartitions};
    // one segment for each node + end containing total size
    static constexpr uint32_t numSegmentOffsets{numSegments+1}; // == 1<<(maxDepth+1)
    // ==> (1<<maxDepth)-1 split planes, no explicit split dimensions or indices needed
    GPUFloatData kdSplitPlanes;
    // starting offsets of points in the kd-tree, including inner nodes
    GPUIntData segmentOffsets;
    // Indirection indices into the original data
    GPUUIntData indirectionIDs;


    struct ConstReference {
        const float* kdSplitPlanes;
        const int* segmentOffsets;
        const uint32_t* indirectionIDs;
    };
    struct Reference {
        float* kdSplitPlanes;
        int* segmentOffsets;
        uint32_t* indirectionIDs;

        operator ConstReference() const {
            return ConstReference {
                kdSplitPlanes,
                segmentOffsets,
                indirectionIDs
            };
        }
    };

    operator ConstReference() const {
        return ConstReference{
            kdSplitPlanes,
            segmentOffsets,
            indirectionIDs
        };
    }
    operator Reference() {
        return Reference{
            kdSplitPlanes,
            segmentOffsets,
            indirectionIDs
        };
    }

    // check if this kd-tree has already been built
    operator bool() const {
        return kdSplitPlanes.size;
    }

    static GPUKDTree buildKDTree(const GPUPointData& points);
};

}

#endif
