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

#ifndef CU3D_POINT_CLOUD_METRICS_CUH
#define CU3D_POINT_CLOUD_METRICS_CUH

#include <cu3d/basic_structs.h>
#include <cu3d/gpu_structs.cuh>

namespace cu3d {

struct Metrics {
    // Hausdorff distance
    float evaluateUnidirectionalHausdorff(const GPUNearestNeighbor& nnResult);
    float evaluateUnidirectionalHausdorff(GPUPointCloud& source, GPUPointCloud& target);
    float evaluateHausdorff(GPUPointCloud& a, GPUPointCloud& b) {
        return std::max(evaluateUnidirectionalHausdorff(a, b), evaluateUnidirectionalHausdorff(b, a));
    }

    // L2 Chamfer distance
    float evaluateUnidirectionalL2Chamfer(const GPUNearestNeighbor& nnResult);
    float evaluateUnidirectionalL2Chamfer(GPUPointCloud& source, GPUPointCloud& target);
    float evaluateL2Chamfer(GPUPointCloud& a, GPUPointCloud& b) {
        return evaluateUnidirectionalL2Chamfer(a, b)+evaluateUnidirectionalL2Chamfer(b, a);
    }

    // L1 Chamfer distance
    float evaluateUnidirectionalL1Chamfer(const GPUNearestNeighbor& nnResult);
    float evaluateUnidirectionalL1Chamfer(GPUPointCloud& source, GPUPointCloud& target);
    float evaluateL1Chamfer(GPUPointCloud& a, GPUPointCloud& b) {
        return evaluateUnidirectionalL1Chamfer(a, b)+evaluateUnidirectionalL1Chamfer(b, a);
    }

    // Completeness
    float evaluateCompleteness(const GPUNearestNeighbor& nnResult, float threshold);
    float evaluateCompleteness(GPUPointCloud& source, GPUPointCloud& target, float threshold);

    // F-Score
    float evaluateFScore(const GPUNearestNeighbor& nnResultPredInGT, const GPUNearestNeighbor& nnResultGTInPred, float threshold) {
        float precision = evaluateCompleteness(nnResultGTInPred, threshold);
        float recall = evaluateCompleteness(nnResultPredInGT, threshold);

        if (precision+recall > 0.0f)
            return 2.0f*precision*recall/(precision+recall);
        return 0.0f;
    }
    float evaluateFScore(GPUPointCloud& pred, GPUPointCloud& gt, float threshold);

    // Normal consistency
    std::tuple<float, float> evaluateNormalConsistency(const GPUPointCloud& source, const GPUPointCloud& target, float threshold, const GPUNearestNeighbor& nnResult);
    std::tuple<float, float> evaluateNormalConsistency(GPUPointCloud& source, GPUPointCloud& target, float threshold);

    // Voxel IoU and F1
    std::tuple<float, float> evaluateIOUAndF1(const GPUFloatVoxelGrid& a, const GPUFloatVoxelGrid& b);
};

}

#endif
