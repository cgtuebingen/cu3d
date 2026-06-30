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

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/tuple.h>

#include <nanobind/ndarray.h>

#include <glog/logging.h>

#include <cstdint>
#include <cstddef>
#include <iostream>

#include <cu3d/gpu_structs.cuh>
#include <cu3d/mesh.cuh>
#include <cu3d/point_cloud.cuh>
#include <cu3d/prng.cuh>

#include <cu3d/metrics.cuh>

using namespace cu3d;

namespace nb = nanobind;

using namespace nb::literals;

#if NB_VERSION_MAJOR > 1
// shapes are signed starting with NB 2, nb::any now stands for any type, not any shape
constexpr auto any_size = -1;
#else
constexpr auto any_size = nb::any;
#endif

constexpr bool USE_DEFENSIVE_SYNCS {true};

template <typename T> using NB1DArrayCPU = nb::ndarray<T, nb::shape<any_size>, nb::c_contig, nb::device::cpu, nb::numpy>;
template <typename T> using NB1DArrayGPU = nb::ndarray<T, nb::shape<any_size>, nb::c_contig, nb::device::cuda, nb::pytorch>;

template <typename T> using NB3DArrayCPU = nb::ndarray<T, nb::shape<any_size, 3>, nb::c_contig, nb::device::cpu, nb::numpy>;
template <typename T> using NB3DArrayGPU = nb::ndarray<T, nb::shape<any_size, 3>, nb::c_contig, nb::device::cuda, nb::pytorch>;

template <typename T> using NB3DGridCPU = nb::ndarray<T, nb::shape<any_size, any_size, any_size>, nb::c_contig, nb::device::cpu, nb::numpy>;
template <typename T> using NB3DGridGPU = nb::ndarray<T, nb::shape<any_size, any_size, any_size>, nb::c_contig, nb::device::cuda, nb::pytorch>;

template <typename T> using NB3DPointCPU = nb::ndarray<T, nb::shape<3>, nb::c_contig, nb::device::cpu, nb::numpy>;

using NBFloatArrayCPU = NB1DArrayCPU<float>;
using NBConstFloatArrayGPU = NB1DArrayGPU<const float>;
using NBIntArrayCPU = NB1DArrayCPU<int32_t>;
using NBConstIntArrayGPU = NB1DArrayGPU<const int32_t>;
using NBUIntArrayCPU = NB1DArrayCPU<uint32_t>;
// uint32_t is currently not supported by pytorch - falling back to int32_t
//using NBConstUIntArrayGPU = NB1DArrayGPU<const uint32_t>;
using NB3DFloatArrayCPU = NB3DArrayCPU<float>;
using NBConst3DFloatArrayGPU = NB3DArrayGPU<const float>;
using NB3DUIntArrayCPU = NB3DArrayCPU<uint32_t>;
using NBConst3DIntArrayGPU = NB3DArrayGPU<const int32_t>;
// uint32_t is currently not supported by pytorch - falling back to int32_t
//using NBConst3DUIntArrayGPU = NB3DArrayGPU<const uint32_t>;
using NB3DFloatGridCPU = NB3DGridCPU<float>;
using NBConst3DFloatGridGPU = NB3DGridGPU<const float>;
using NB3DUIntGridCPU = NB3DGridCPU<uint32_t>;
using NBConst3DUIntGridGPU = NB3DGridGPU<const uint32_t>;
using NBConstFloat3DPointCPU = NB3DPointCPU<const float>;

template<typename T>
struct VecWrapper {
    std::vector<T> data;

    nb::capsule createNBCapsule() {
        return nb::capsule(this, [](void* p) noexcept { delete reinterpret_cast<VecWrapper<T>*>(p); });
    }
};

struct GlobalState {
    GlobalState() {
        google::InitGoogleLogging("cu3d");
        google::LogToStderr();
#ifndef NDEBUG
        google::SetVLOGLevel("*", 4);
#endif

        cudaStreamCreate(&stream);
    }

    GlobalState(const GlobalState&) = delete;
    GlobalState& operator=(const GlobalState&) = delete;
    ~GlobalState() {
        cudaStreamDestroy(stream);
    }

    int gpu_id = 0;
    cudaStream_t stream = 0;
};

static GlobalState global{};


NB_MODULE(cu3d, m) {
    m.def("set_log_level", [](int log_level) -> void {google::SetVLOGLevel("*", log_level);}, "log_level"_a);

    m.def("set_gpu_id", [](int gpu_id) -> void {
        if (global.stream)
            CHECK_CUDA(cudaStreamDestroy(global.stream));
        CHECK_CUDA(cudaSetDevice(gpu_id));
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDeviceProperties(&prop, gpu_id));
        global.gpu_id = gpu_id;
        CHECK_CUDA(cudaStreamCreate(&global.stream));
        VLOG(1) << "Selected GPU " << gpu_id << ": " << prop.name << " (" << MemorySize{prop.totalGlobalMem} << ").";
    }, "gpu_id"_a, "Selects the GPU based on the CUDA device id. Please make sure to select the GPU before allocating any memory.");
    m.def("get_gpu_id", []() -> int {
        return global.gpu_id;
    });

    nb::class_<Point3D>(m, "Point3D")
        .def(nb::init<>())
        .def(nb::init<float, float, float>())
        .def("__init__",
             [](Point3D* p, const NBConstFloat3DPointCPU& array) -> void {
                new (p) Point3D{array.data()[0], array.data()[1], array.data()[2]};
             }
        )
        .def_rw("x", &Point3D::x)
        .def_rw("y", &Point3D::y)
        .def_rw("z", &Point3D::z)
        ;
    nb::class_<Vector3D>(m, "Vector3D")
        .def(nb::init<>())
        .def(nb::init<float, float, float>())
        .def("__init__",
             [](Vector3D* v, const NBConstFloat3DPointCPU& array) -> void {
                new (v) Vector3D{array.data()[0], array.data()[1], array.data()[2]};
             }
        )
        .def_rw("x", &Vector3D::x)
        .def_rw("y", &Vector3D::y)
        .def_rw("z", &Vector3D::z)
        ;
    nb::class_<Normal3D>(m, "Normal3D")
        .def(nb::init<>())
        .def(nb::init<float, float, float>())
        .def("__init__",
             [](Normal3D* n, const NBConstFloat3DPointCPU& array) -> void {
                new (n) Normal3D{array.data()[0], array.data()[1], array.data()[2]};
             }
        )
        .def_rw("x", &Normal3D::x)
        .def_rw("y", &Normal3D::y)
        .def_rw("z", &Normal3D::z)
        ;
    nb::implicitly_convertible<NBConstFloat3DPointCPU, Point3D>();
    nb::implicitly_convertible<NBConstFloat3DPointCPU, Vector3D>();
    nb::implicitly_convertible<NBConstFloat3DPointCPU, Normal3D>();

    nb::class_<GPUFloatData>(m, "GPUFloatData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUFloatData* data, const NBFloatArrayCPU& array) -> void {
                new (data) GPUFloatData{{array.data(), array.size()}, global.stream};
            }
        )
        .def("__init__",
             [](GPUFloatData* data, const NBConstFloatArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUFloatData{array.size(), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, global.stream));
                CHECK_CUDA(cudaStreamSynchronize(global.stream));
            }
        )
        .def("__len__",
            [](const GPUFloatData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUFloatData& data) -> NBConstFloatArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConstFloatArrayGPU{data, {data.size}, nb::handle(), {}, nb::dtype<const float>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUFloatData& data) -> NBFloatArrayCPU {
                VecWrapper<float>* cpuData = new VecWrapper<float>{data};
                return NBFloatArrayCPU{cpuData->data.data(), {cpuData->data.size()}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUIntData>(m, "GPUIntData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUIntData* data, const NBIntArrayCPU& array) -> void {
                new (data) GPUIntData{{array.data(), array.size()}, global.stream};
            }
        )
        .def("__init__",
             [](GPUIntData* data, const NBConstIntArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUIntData{array.size(), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUIntData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUIntData& data) -> NBConstIntArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConstIntArrayGPU{data, {data.size}, nb::handle(), {}, nb::dtype<const int32_t>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUIntData& data) -> NBIntArrayCPU {
                VecWrapper<int32_t>* cpuData = new VecWrapper<int32_t>{data};
                return NBIntArrayCPU{cpuData->data.data(), {cpuData->data.size()}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUUIntData>(m, "GPUUIntData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUUIntData* data, const NBUIntArrayCPU& array) -> void {
                new (data) GPUUIntData{{array.data(), array.size()}, global.stream};
            }
        )
        .def("__init__",
            // NOTE: mapping from int32_t for pytorch compatibility
             [](GPUUIntData* data, const NBConstIntArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUUIntData{array.size(), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUUIntData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUUIntData& data) -> NBConstIntArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                // NOTE: mapping to int32_t for pytorch compatibility
                return NBConstIntArrayGPU{data, {data.size}, nb::handle(), {}, nb::dtype<const int32_t>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUUIntData& data) -> NBUIntArrayCPU {
                VecWrapper<uint32_t>* cpuData = new VecWrapper<uint32_t>{data};
                return NBUIntArrayCPU{cpuData->data.data(), {cpuData->data.size()}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUPointData>(m, "GPUPointData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUPointData* data, const NB3DFloatArrayCPU& array) -> void {
                const float* arrayData = array.data();
                const Point3D* pointData = reinterpret_cast<const Point3D*>(arrayData);
                const size_t numPoints = array.shape(0);
                new (data) GPUPointData{{pointData, numPoints}, global.stream};
            }
        )
        .def("__init__",
             [](GPUPointData* data, const NBConst3DFloatArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUPointData{array.shape(0), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUPointData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUPointData& data) -> NBConst3DFloatArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConst3DFloatArrayGPU{data, {data.size, 3}, nb::handle(), {}, nb::dtype<const float>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUPointData& data) -> NB3DFloatArrayCPU {
                VecWrapper<Point3D>* cpuData = new VecWrapper<Point3D>{data};
                return NB3DFloatArrayCPU{cpuData->data.data(), {cpuData->data.size(), 3}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUVectorData>(m, "GPUVectorData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUVectorData* data, const NB3DFloatArrayCPU& array) -> void {
                const float* arrayData = array.data();
                const Vector3D* vectorData = reinterpret_cast<const Vector3D*>(arrayData);
                const size_t numVectors = array.shape(0);
                new (data) GPUVectorData{{vectorData, numVectors}, global.stream};
            }
        )
        .def("__init__",
             [](GPUVectorData* data, const NBConst3DFloatArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUVectorData{array.shape(0), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUVectorData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUVectorData& data) -> NBConst3DFloatArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConst3DFloatArrayGPU{data, {data.size, 3}, nb::handle(), {}, nb::dtype<const float>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUVectorData& data) -> NB3DFloatArrayCPU {
                VecWrapper<Vector3D>* cpuData = new VecWrapper<Vector3D>{data};
                return NB3DFloatArrayCPU{cpuData->data.data(), {cpuData->data.size(), 3}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUNormalData>(m, "GPUNormalData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUNormalData* data, const NB3DFloatArrayCPU& array) -> void {
                const float* arrayData = array.data();
                const Normal3D* normalData = reinterpret_cast<const Normal3D*>(arrayData);
                const size_t numNormals = array.shape(0);
                new (data) GPUNormalData{{normalData, numNormals}, global.stream};
            }
        )
        .def("__init__",
             [](GPUNormalData* data, const NBConst3DFloatArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUNormalData{array.shape(0), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUNormalData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUNormalData& data) -> NBConst3DFloatArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConst3DFloatArrayGPU{data, {data.size, 3}, nb::handle(), {}, nb::dtype<const float>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUNormalData& data) -> NB3DFloatArrayCPU {
                VecWrapper<Normal3D>* cpuData = new VecWrapper<Normal3D>{data};
                return NB3DFloatArrayCPU{cpuData->data.data(), {cpuData->data.size(), 3}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUTriangleData>(m, "GPUTriangleData")
        .def(nb::init<>())
        .def("__init__",
             [](GPUTriangleData* data, const NB3DUIntArrayCPU& array) -> void {
                const uint32_t* arrayData = array.data();
                const Triangle* triangleData = reinterpret_cast<const Triangle*>(arrayData);
                const size_t numTriangles = array.shape(0);
                new (data) GPUTriangleData{{triangleData, numTriangles}, global.stream};
            }
        )
        // NOTE: mapping from int32_t for pytorch compatibility
        .def("__init__",
             [](GPUTriangleData* data, const NBConst3DIntArrayGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUTriangleData{array.shape(0), global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUTriangleData& data) -> size_t {
                return data.size;
            })
        .def("cuda",
            [](GPUTriangleData& data) -> NBConst3DIntArrayGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                // NOTE: mapping to int32_t for pytorch compatibility
                return NBConst3DIntArrayGPU{data, {data.size, 3}, nb::handle(), {}, nb::dtype<const int32_t>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUTriangleData& data) -> NB3DUIntArrayCPU {
                VecWrapper<Triangle>* cpuData = new VecWrapper<Triangle>{data};
                return NB3DUIntArrayCPU{cpuData->data.data(), {cpuData->data.size(), 3}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUFloatVoxelGrid>(m, "GPUFloatVoxelGrid")
        .def(nb::init<>())
        .def("__init__",
             [](GPUFloatVoxelGrid* data, const NB3DFloatGridCPU& array) -> void {
                const float* floatData = array.data();
                const size_t numFloats = array.shape(0)*array.shape(1)*array.shape(2);
                new (data) GPUFloatVoxelGrid{{floatData, numFloats}, {array.shape(0), array.shape(1), array.shape(2)}, global.stream};
            }
        )
        .def("__init__",
             [](GPUFloatVoxelGrid* data, const NBConst3DFloatGridGPU& array) -> void {
                if constexpr (USE_DEFENSIVE_SYNCS)
                    CHECK_CUDA(cudaDeviceSynchronize());
                new (data) GPUFloatVoxelGrid{{array.shape(0), array.shape(1), array.shape(2)}, global.stream};
                CHECK_EQ(data->size_bytes(), array.nbytes());
                CHECK_CUDA(cudaMemcpyAsync(data->data.get(), array.data(), data->size_bytes(), cudaMemcpyDeviceToDevice, data->stream));
                CHECK_CUDA(cudaStreamSynchronize(data->stream));
            }
        )
        .def("__len__",
            [](const GPUFloatVoxelGrid& data) -> size_t {
                return data.shape.z;
            })
        .def_prop_ro("shape", [](const GPUFloatVoxelGrid& data) -> std::tuple<size_t, size_t, size_t> { return {data.shape.z, data.shape.y, data.shape.x}; })
        .def("cuda",
            [](GPUFloatVoxelGrid& data) -> NBConst3DFloatGridGPU {
                CHECK_CUDA(cudaStreamSynchronize(data.stream));
                return NBConst3DFloatGridGPU{data, {data.shape.z, data.shape.y, data.shape.x}, nb::handle(), {}, nb::dtype<const float>(), nb::device::cuda::value, global.gpu_id};
            }, nb::rv_policy::reference_internal
        )
        .def("cpu",
            [](GPUFloatVoxelGrid& data) -> NB3DFloatGridCPU {
                VecWrapper<float>* cpuData = new VecWrapper<float>{data};
                return NB3DFloatGridCPU{cpuData->data.data(), {data.shape.z, data.shape.y, data.shape.x}, cpuData->createNBCapsule()};
            }
        )
        ;

    nb::class_<GPUMesh>(m, "GPUMesh")
        .def(nb::init<const GPUPointData&, const GPUTriangleData&>())
        // initialize directly from ndarray to avoid a copy
        .def("__init__",
            [](GPUMesh* mesh, const NB3DFloatArrayCPU& vertices, const NB3DUIntArrayCPU& faces) -> void {
                const float* vertexData = vertices.data();
                const Point3D* pointData = reinterpret_cast<const Point3D*>(vertexData);
                const size_t numVertices = vertices.shape(0);
                const uint32_t* faceData = faces.data();
                const Triangle* triangleData = reinterpret_cast<const Triangle*>(faceData);
                const size_t numFaces = faces.shape(0);
                new (mesh) GPUMesh{{std::span<const Point3D>{pointData, numVertices}, global.stream}, {std::span<const Triangle>{triangleData, numFaces}, global.stream}};
            }
        )
        .def_ro("vertices", &GPUMesh::vertices)
        .def_ro("faces", &GPUMesh::faces)
        .def_static("load_obj", [](const std::filesystem::path& filename) { return GPUMesh::loadObj(filename, global.stream); }, "filename"_a)
        .def("save_obj", &GPUMesh::saveOBJ, "path"_a)
        .def("sample_pointcloud", &GPUMesh::samplePointCloud, "prng"_a, "num_points"_a)
        .def("compute_sdf_grid_brute_force",
             [](GPUMesh& mesh, Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis) -> std::tuple<GPUFloatVoxelGrid, GPUFloatVoxelGrid> {
                 return mesh.computeSDFGridBruteForce(aabbMin, aabbMax, samplesPerAxis);
            }, "aabbMin"_a, "aabbMax"_a, "samplesPerAxis"_a)
        .def("compute_sdf_grid",
             [](GPUMesh& mesh, Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis) -> std::tuple<GPUFloatVoxelGrid, GPUFloatVoxelGrid> {
                 return mesh.computeSDFGrid(aabbMin, aabbMax, samplesPerAxis);
            }, "aabbMin"_a, "aabbMax"_a, "samplesPerAxis"_a)
        ;

    nb::implicitly_convertible<NB3DFloatArrayCPU, GPUPointData>();
    nb::implicitly_convertible<NB3DUIntArrayCPU, GPUTriangleData>();

    nb::class_<GPUPointCloud>(m, "GPUPointCloud")
        .def(nb::init<>())
        .def(nb::init<const GPUPointData&, const GPUNormalData&>())
        .def_ro("vertices", &GPUPointCloud::vertices)
        .def_ro("normals", &GPUPointCloud::normals)
        .def_ro("nn_index", &GPUPointCloud::nn_index)
        .def("save_obj", &GPUPointCloud::saveOBJ, "path"_a)
        .def("find_nearest_neighbors_brute_force", &GPUPointCloud::findNearestNeighborsBruteForce, "target"_a)
        .def("find_nearest_neighbors", &GPUPointCloud::findNearestNeighbors, "target"_a)
        ;

    nb::class_<GPUPointCloud::NearestNeighborIndex>(m, "GPUPointCloudIndex")
        .def(nb::init<>())
        .def_ro("kd_split_planes", &GPUPointCloud::NearestNeighborIndex::kdSplitPlanes)
        .def_ro("segment_offsets", &GPUPointCloud::NearestNeighborIndex::segmentOffsets)
        ;

    nb::class_<PRNG>(m, "PRNG")
        .def(nb::init<>())
        ;

    nb::class_<GPUNearestNeighbor>(m, "GPUNearestNeighbor")
        .def(nb::init<>())
        .def_ro("index", &GPUNearestNeighbor::index)
        .def_ro("distance", &GPUNearestNeighbor::distance)
        ;

    nb::class_<GPUSDF>(m, "GPUSDF")
        .def(nb::init<>())
        .def(nb::init<const GPUFloatVoxelGrid&, const GPUFloatVoxelGrid&>())
        .def_ro("signed_distances", &GPUSDF::signedDistances)
        .def_ro("dot_products", &GPUSDF::dotProducts)
        ;

    nb::class_<Metrics>(m, "Metrics")
        .def(nb::init<>())
        .def("evaluate_unidirectional_hausdorff", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateUnidirectionalHausdorff), "from"_a, "to"_a)
        .def("evaluate_unidirectional_hausdorff", static_cast<float (Metrics::*)(const GPUNearestNeighbor&)>(&Metrics::evaluateUnidirectionalHausdorff), "nn_result"_a)
        .def("evaluate_hausdorff", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateHausdorff), "a"_a, "b"_a)
        .def("evaluate_unidirectional_l2_chamfer", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateUnidirectionalL2Chamfer), "from"_a, "to"_a)
        .def("evaluate_unidirectional_l2_chamfer", static_cast<float (Metrics::*)(const GPUNearestNeighbor&)>(&Metrics::evaluateUnidirectionalL2Chamfer), "nn_result"_a)
        .def("evaluate_l2_chamfer", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateL2Chamfer), "a"_a, "b"_a)
        .def("evaluate_unidirectional_l1_chamfer", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateUnidirectionalL1Chamfer), "from"_a, "to"_a)
        .def("evaluate_unidirectional_l1_chamfer", static_cast<float (Metrics::*)(const GPUNearestNeighbor&)>(&Metrics::evaluateUnidirectionalL1Chamfer), "nn_result"_a)
        .def("evaluate_l1_chamfer", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&)>(&Metrics::evaluateL1Chamfer), "a"_a, "b"_a)
        .def("evaluate_completeness", static_cast<float (Metrics::*)(const GPUNearestNeighbor&, float)>(&Metrics::evaluateCompleteness), "nn_result"_a, "threshold"_a)
        .def("evaluate_completeness", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&, float)>(&Metrics::evaluateCompleteness), "from"_a, "to"_a, "threshold"_a)
        .def("evaluate_normal_consistency", static_cast<std::tuple<float, float> (Metrics::*)(const GPUPointCloud&, const GPUPointCloud&, float, const GPUNearestNeighbor&)>(&Metrics::evaluateNormalConsistency), "from"_a, "to"_a, "inaccurate_normal_threshold"_a, "nn_result"_a)
        .def("evaluate_normal_consistency", static_cast<std::tuple<float, float> (Metrics::*)(GPUPointCloud&, GPUPointCloud&, float)>(&Metrics::evaluateNormalConsistency), "from"_a, "to"_a, "inaccurate_normal_threshold"_a)
        .def("evaluate_fscore", static_cast<float (Metrics::*)(const GPUNearestNeighbor&, const GPUNearestNeighbor&, float)>(&Metrics::evaluateFScore), "nn_result_pred_in_gt"_a, "nn_result_gt_in_pred"_a, "threshold"_a)
        .def("evaluate_fscore", static_cast<float (Metrics::*)(GPUPointCloud&, GPUPointCloud&, float)>(&Metrics::evaluateFScore), "pred"_a, "gt"_a, "threshold"_a)
        .def("evaluate_iou_and_f1", &Metrics::evaluateIOUAndF1, "prediction"_a, "ground_truth"_a)
        ;

}
