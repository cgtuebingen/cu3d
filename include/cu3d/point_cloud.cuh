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

#ifndef CU3D_POINT_CLOUD_CUH
#define CU3D_POINT_CLOUD_CUH

#include <cu3d/utils.cuh>
#include <cu3d/basic_structs.h>
#include <cu3d/cpu_structs.h>
#include <cu3d/gpu_structs.cuh>
#include <cu3d/kd_tree.cuh>

#include <cassert>
#include <filesystem>

namespace cu3d {

struct GPUPointCloud {
    GPUPointData vertices;
    GPUNormalData normals;

    using NearestNeighborIndex = GPUKDTree<15>;
    NearestNeighborIndex nn_index;

    struct ConstReference {
        const Point3D* vertices;
        const Normal3D* normals;
        size_t num_vertices;
    };
    struct Reference {
        Point3D* vertices;
        Normal3D* normals;
        size_t num_vertices;

        operator ConstReference() const {
            return ConstReference {
                vertices,
                normals,
                num_vertices
            };
        }
    };

    operator ConstReference() const {
        assert(vertices.size == normals.size);
        return ConstReference{
            vertices,
            normals,
            vertices.size
        };
    }
    operator Reference() {
        assert(vertices.size == normals.size);
        return Reference{
            vertices,
            normals,
            vertices.size
        };
    }

    void saveOBJ(const std::filesystem::path& filename) const {
        const CPUPointCloud point_cloud{vertices, normals};
        point_cloud.saveOBJ(filename);
    }


    GPUNearestNeighbor findNearestNeighborsBruteForce(const GPUPointCloud& target) const;
    GPUNearestNeighbor findNearestNeighbors(GPUPointCloud& target);

    void buildNearestNeighborIndex();
};

}

#endif
