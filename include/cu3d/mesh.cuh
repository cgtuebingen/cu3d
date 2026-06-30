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

#ifndef CU3D_MESH_CUH
#define CU3D_MESH_CUH

#include <cu3d/utils.cuh>
#include <cu3d/basic_structs.h>
#include <cu3d/cpu_structs.h>
#include <cu3d/gpu_structs.cuh>
#include <cu3d/kd_tree.cuh>

#include <cstddef>
#include <cassert>
#include <filesystem>

namespace cu3d {

struct GPUMesh {
    GPUPointData vertices;
    GPUTriangleData faces;

    struct PointSamplingData {
        GPUNormalData faceNormals;
        GPUFloatData faceAreas;
        GPUFloatData cdf;
        GPUFloatData totalFaceArea;

        operator bool() const {
            return totalFaceArea.size;
        }

        struct ConstReference {
            const Normal3D* faceNormals;
            const float* faceAreas;
            const float* cdf;
            const float* totalFaceArea;
            size_t num_elements;
        };
        struct Reference {
            Normal3D* faceNormals;
            float* faceAreas;
            float* cdf;
            float* totalFaceArea;
            size_t num_elements;

            operator ConstReference() const {
                return ConstReference {
                    faceNormals,
                    faceAreas,
                    cdf,
                    totalFaceArea,
                    num_elements
                };
            }
        };

        operator ConstReference() const {
            assert(faceNormals.size == faceAreas.size && faceAreas.size == cdf.size);
            return ConstReference {
                faceNormals,
                faceAreas,
                cdf,
                totalFaceArea,
                cdf.size
            };
        }
        operator Reference() {
            assert(faceNormals.size == faceAreas.size && faceAreas.size == cdf.size);
            return Reference {
                faceNormals,
                faceAreas,
                cdf,
                totalFaceArea,
                cdf.size
            };
        }
    } point_sampling_data {};

    struct SDFSamplingData {
        GPUNormalData smoothVertexNormals;
        using SDFSamplingIndex = GPUKDTree<12>;
        SDFSamplingIndex sdf_index;
        GPUTriangleData sortedFaces;
        GPUAABB aabbs;

        operator bool() const {
            return smoothVertexNormals.size;
        }

        struct ConstReference {
            const Normal3D* smoothVertexNormals;
            size_t num_vertices;
            SDFSamplingIndex::ConstReference sdf_index;
            GPUTriangleData::ConstReference sortedFaces;
            GPUAABB::ConstReference aabbs;
        };
        struct Reference {
            Normal3D* smoothVertexNormals;
            size_t num_vertices;
            SDFSamplingIndex::Reference sdf_index;
            GPUTriangleData::Reference sortedFaces;
            GPUAABB::Reference aabbs;

            operator ConstReference() const {
                return ConstReference {
                    smoothVertexNormals,
                    num_vertices,
                    sdf_index,
                    sortedFaces,
                    aabbs
                };
            }
        };

        operator ConstReference() const {
            return ConstReference {
                smoothVertexNormals,
                smoothVertexNormals.size,
                sdf_index,
                sortedFaces,
                aabbs
            };
        }
        operator Reference() {
            return Reference {
                smoothVertexNormals,
                smoothVertexNormals.size,
                sdf_index,
                sortedFaces,
                aabbs
            };
        }
    } sdf_sampling_data {};

    struct ConstReference {
        const Point3D* vertices;
        size_t num_vertices;
        const Triangle* faces;
        size_t num_faces;
        PointSamplingData::ConstReference point_sampling_data;
        SDFSamplingData::ConstReference sdf_sampling_data;
    };
    struct Reference {
        Point3D* vertices;
        size_t num_vertices;
        Triangle* faces;
        size_t num_faces;
        PointSamplingData::Reference point_sampling_data;
        SDFSamplingData::Reference sdf_sampling_data;

        operator ConstReference() const {
            return ConstReference {
                vertices,
                num_vertices,
                faces,
                num_faces,
                point_sampling_data,
                sdf_sampling_data
            };
        }
    };

    operator ConstReference() const {
        return ConstReference {
            vertices,
            vertices.size,
            faces,
            faces.size,
            point_sampling_data,
            sdf_sampling_data
        };
    }
    operator Reference() {
        return Reference {
            vertices,
            vertices.size,
            faces,
            faces.size,
            point_sampling_data,
            sdf_sampling_data
        };
    }

    static GPUMesh loadObj(const std::filesystem::path& filename, cudaStream_t stream) {
        CPUMesh mesh = CPUMesh::loadObj(filename);
        return GPUMesh{{mesh.vertices, stream}, {mesh.faces, stream}};
    }

    void saveOBJ(const std::filesystem::path& filename) const {
        const CPUMesh mesh{vertices, faces};
        mesh.saveOBJ(filename);
    }

    GPUPointCloud samplePointCloud(PRNG& prng, size_t numPoints);

    GPUSDF computeSDFGridBruteForce(Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis);
    GPUSDF computeSDFGrid(Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis);

    void computePointSamplingData();
    void computeSDFSamplingData();
};

}

#endif
