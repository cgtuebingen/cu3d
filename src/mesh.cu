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

#include <cu3d/mesh.cuh>

#include <cu3d/cub_wrapper.cuh>
#include <cu3d/prng.cuh>
#include <cu3d/kd_tree.cuh>

#include <cu3d/device_inline.cuh>
#include <cu3d/point_cloud.cuh>

#include <glog/logging.h>

#include <algorithm>

using namespace cu3d;

static constexpr bool CHECK_FOR_NANS {false};
static constexpr uint32_t FULL_MASK = 0xFFFFFFFFU;

__global__ void cu3dSamplePointCloud(GPUMesh::ConstReference mesh, GPUPointCloud::Reference pc, GPUFloatData::ConstReference rand0, GPUFloatData::ConstReference rand1, GPUFloatData::ConstReference rand2) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < pc.num_vertices) {
        // binary search
        // based on https://cplusplus.com/reference/algorithm/lower_bound/
        const size_t num_faces = mesh.num_faces;

        size_t pos = 0;
        {
            ssize_t count = static_cast<ssize_t>(num_faces);

            const float target = rand0.data[tid];

            while (count > 0) {
                const ssize_t step = count/2;
                const float cdfValue = mesh.point_sampling_data.cdf[pos+step];
                if (cdfValue < target) {
                    pos += step+1;
                    count -= step+1;
                }
                else {
                    count = step;
                }
            }
            __syncwarp();
            pos = min(pos, num_faces-1);
        }

        float lambda2 = rand1.data[tid];
        float lambda3 = rand2.data[tid];

        // map from square to triangle via reflection
        if (lambda2 + lambda3 > 1.0f) {
            lambda2 = 1.0f - lambda2;
            lambda3 = 1.0f - lambda3;
        }

        const float lambda1 = 1.0f - lambda2 - lambda3;

        const Triangle& t = mesh.faces[pos];

        pc.normals[tid] = mesh.point_sampling_data.faceNormals[pos];

        Point3D a = mesh.vertices[t.v1];
        a *= lambda1;
        Point3D b = mesh.vertices[t.v2];
        b *= lambda2;
        Point3D c = mesh.vertices[t.v3];
        c *= lambda3;

        pc.vertices[tid] = a + b + c;
    }
}

GPUPointCloud GPUMesh::samplePointCloud(PRNG& prng, size_t numPoints) {
    const cudaStream_t stream = vertices.stream;
    CHECK_EQ(vertices.stream, faces.stream);

    computePointSamplingData();
    VLOG(3) << "Sampling point cloud...";

    if (!point_sampling_data)
        throw std::runtime_error("Generation of point sampling data failed. Cannot sample point cloud.");

    GPUPointCloud result{
        .vertices{numPoints, stream},
        .normals{numPoints, stream}
    };

    // generate random numbers in (0, 1]
    const GPUFloatData rand0 = prng.generateUniform(numPoints, stream);
    const GPUFloatData rand1 = prng.generateUniform(numPoints, stream);
    const GPUFloatData rand2 = prng.generateUniform(numPoints, stream);

    const KernelSize sizes = getKernelSize(numPoints);
    cu3dSamplePointCloud<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this, result, rand0, rand1, rand2);

    return result;
}

__global__ void cu3dComputeFaceAreasAndNormals(GPUMesh::Reference mesh) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < mesh.num_faces) {
        const Triangle t = mesh.faces[tid];
        const Point3D a = mesh.vertices[t.v1];
        const Point3D b = mesh.vertices[t.v2];
        const Point3D c = mesh.vertices[t.v3];

        const Vector3D ab = b-a;
        const Vector3D ac = c-a;

        const Vector3D up = cross(ab, ac);
        float twoArea = norm(up);

        const Vector3D normal = up*(1.0f/twoArea);

        mesh.point_sampling_data.faceNormals[tid].x = normal.x;
        mesh.point_sampling_data.faceNormals[tid].y = normal.y;
        mesh.point_sampling_data.faceNormals[tid].z = normal.z;
        mesh.point_sampling_data.faceAreas[tid] = twoArea*0.5f;
    }
}

__global__ void cu3dNormalize(GPUFloatData::Reference data, GPUFloatData::ConstReference max) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < data.num_elements) {
        data.data[tid] = data.data[tid]/max.data[0];
    }
}

void GPUMesh::computePointSamplingData() {
    if (point_sampling_data) {
        return;
    }
    VLOG(3) << "Computing mesh sampling data...";

    const cudaStream_t stream = vertices.stream;
    CHECK_EQ(vertices.stream, faces.stream);

    const size_t numFaces = faces.size;

    if (!numFaces)
        throw std::runtime_error("Cannot compute mesh sampling data. Mesh contains no faces!");

    point_sampling_data = GPUMesh::PointSamplingData {
        .faceNormals = GPUNormalData{numFaces, stream},
        .faceAreas = GPUFloatData{numFaces, stream},
        .cdf = GPUFloatData{numFaces, stream},
        .totalFaceArea = GPUFloatData{numFaces, stream}
    };

    KernelSize sizes = getKernelSize(numFaces);
    cu3dComputeFaceAreasAndNormals<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this);

    point_sampling_data.totalFaceArea = deviceReduceSum(point_sampling_data.faceAreas);
    point_sampling_data.cdf = deviceScanInclusiveSum(point_sampling_data.faceAreas);

    cu3dNormalize<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(point_sampling_data.cdf, point_sampling_data.totalFaceArea);

    VLOG(3) << "done.";

    if (VLOG_IS_ON(3)) {
        VLOG(3) << "Processed " << numFaces << " faces.";
        const float totalFaceArea = point_sampling_data.totalFaceArea.item();
        VLOG(3) << "Total face area: " << totalFaceArea;
    }
}

__global__ void cu3dComputeSmoothVertexNormals(GPUMesh::Reference mesh) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < mesh.num_faces) {
        const Triangle t = mesh.faces[tid];
        const Point3D a = mesh.vertices[t.v1];
        const Point3D b = mesh.vertices[t.v2];
        const Point3D c = mesh.vertices[t.v3];

        const Vector3D ab = b-a;
        const Vector3D ac = c-a;
        const Vector3D bc = c-b;

        const Vector3D up = cross(ab, ac);
        const float normalization = 1.0f/norm(up);

        if (std::isinf(normalization))
            return;

        if constexpr (CHECK_FOR_NANS)
        if (std::isnan(normalization))
            printf("tid: %u | normalization: %f\n", tid, normalization);

        const Vector3D normal = up*normalization;

        const float normAB = norm(ab);
        const float normAC = norm(ac);
        const float normBC = norm(bc);

        const float cosA =  dot(ab,ac)/(normAB*normAC);
        const float cosB = -dot(ab,bc)/(normAB*normBC);
        const float cosC =  dot(ac,bc)/(normAC*normBC);

        // these should sum up to pi (we could skip computing one of them)
        // some might be a little off (if mesh is degenerate), producing values > 1 or < -1
        const float radA = acos(max(-1.0f, min(1.0f, cosA)));
        const float radB = acos(max(-1.0f, min(1.0f, cosB)));
        const float radC = acos(max(-1.0f, min(1.0f, cosC)));

        if constexpr (CHECK_FOR_NANS)
        if (std::isnan(radA) || std::isnan(radB) || std::isnan(radC))
            printf("tid: %u | radA: %f, radB: %f, radC: %f | cosA: %f, cosB: %f, cosC: %f\n", tid, radA, radB, radC, cosA, cosB, cosC);

        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v1].x, normal.x*radA);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v1].y, normal.y*radA);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v1].z, normal.z*radA);

        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v2].x, normal.x*radB);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v2].y, normal.y*radB);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v2].z, normal.z*radB);

        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v3].x, normal.x*radC);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v3].y, normal.y*radC);
        atomicAdd(&mesh.sdf_sampling_data.smoothVertexNormals[t.v3].z, normal.z*radC);
    }
}

__global__ void cu3dNormalizeNormals(GPUNormalData::Reference normals) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < normals.num_elements) {
        Normal3D n = normals.data[tid];
        const float normalization = (1.0f/norm(n));

        if (!std::isinf(normalization))
            n *= normalization;

        if constexpr (CHECK_FOR_NANS)
        if (std::isnan(n.x) || std::isnan(n.y) || std::isnan(n.z))
            printf("tid: %u, x: %f, y: %f, z: %f | normalization: %f\n", tid, n.x, n.y, n.z, normalization);

        normals.data[tid] = n;
    }
}

__global__ void cu3dComputeTriangleCenters(const GPUMesh::ConstReference mesh, GPUPointData::Reference triangleCenters) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < mesh.num_faces) {
        const Triangle t = mesh.faces[tid];
        const Point3D a = mesh.vertices[t.v1];
        const Point3D b = mesh.vertices[t.v2];
        const Point3D c = mesh.vertices[t.v3];

        const Point3D center = (a+b+c)*(1.0f/3.0f);

        triangleCenters.data[tid].x = center.x;
        triangleCenters.data[tid].y = center.y;
        triangleCenters.data[tid].z = center.z;
    }
}

__global__ void cu3dGatherTriangles(GPUTriangleData::ConstReference faces, GPUUIntData::ConstReference indirectionIndices, GPUTriangleData::Reference result) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < faces.num_elements) {
        result.data[tid] = faces.data[indirectionIndices.data[tid]];
    }
}

__global__ void cu3dComputeAABBs(GPUMesh::Reference mesh, uint32_t numNodes, uint32_t numDataPartitions) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < numDataPartitions) {
        static constexpr float inf = std::numeric_limits<float>::infinity();
        Point3D min{inf, inf, inf};
        Point3D max{-inf, -inf, -inf};

        uint32_t begin = mesh.sdf_sampling_data.sdf_index.segmentOffsets[numNodes+tid];
        uint32_t end = mesh.sdf_sampling_data.sdf_index.segmentOffsets[numNodes+tid+1];
        if (tid == numDataPartitions-1)
            end = mesh.num_faces;

        for (uint32_t i=begin; i<end; ++i) {
            const Triangle t = mesh.sdf_sampling_data.sortedFaces.data[i];
            const Point3D a = mesh.vertices[t.v1];
            const Point3D b = mesh.vertices[t.v2];
            const Point3D c = mesh.vertices[t.v3];

            min.x = std::min({min.x, a.x, b.x, c.x});
            min.y = std::min({min.y, a.y, b.y, c.y});
            min.z = std::min({min.z, a.z, b.z, c.z});

            max.x = std::max({max.x, a.x, b.x, c.x});
            max.y = std::max({max.y, a.y, b.y, c.y});
            max.z = std::max({max.z, a.z, b.z, c.z});
        }

        mesh.sdf_sampling_data.aabbs.min.data[numNodes+tid] = min;
        mesh.sdf_sampling_data.aabbs.max.data[numNodes+tid] = max;

        /*
        if (std::isinf(min.x) || std::isinf(min.y) || std::isinf(min.z) || std::isinf(max.x) || std::isinf(max.y) || std::isinf(max.z))
            printf("cu3dComputeAABBs | tid %u | min: %f, %f, %f | max: %f, %f, %f\n", tid, min.x, min.y, min.z, max.x, max.y, max.z);
        */
    }
}

__global__ void cu3dPropagateAABBs(GPUMesh::Reference mesh, uint32_t numPreviousNodes, uint32_t numLastLayerNodes) {
    uint32_t tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid < numLastLayerNodes) {
        const uint32_t current = numPreviousNodes+tid;
        const uint32_t left = current*2+1;
        const uint32_t right = current*2+2;

        Point3D minLeft = mesh.sdf_sampling_data.aabbs.min.data[left];
        Point3D minRight = mesh.sdf_sampling_data.aabbs.min.data[right];
        Point3D maxLeft = mesh.sdf_sampling_data.aabbs.max.data[left];
        Point3D maxRight = mesh.sdf_sampling_data.aabbs.max.data[right];

        Point3D min {
            std::min(minLeft.x, minRight.x),
            std::min(minLeft.y, minRight.y),
            std::min(minLeft.z, minRight.z)
        };

        Point3D max {
            std::max(maxLeft.x, maxRight.x),
            std::max(maxLeft.y, maxRight.y),
            std::max(maxLeft.z, maxRight.z)
        };

        mesh.sdf_sampling_data.aabbs.min.data[current] = min;
        mesh.sdf_sampling_data.aabbs.max.data[current] = max;

        /*
        if (std::isinf(min.x) || std::isinf(min.y) || std::isinf(min.z) || std::isinf(max.x) || std::isinf(max.y) || std::isinf(max.z))
            printf("cu3dPropagateAABBs | tid %u | min: %f, %f, %f | max: %f, %f, %f\n", tid, min.x, min.y, min.z, max.x, max.y, max.z);
        */
    }
}

void GPUMesh::computeSDFSamplingData() {
    if (sdf_sampling_data.smoothVertexNormals.size) {
        VLOG(4) << "SDF sampling data is already computed.";
        return;
    }
    VLOG(3) << "Computing SDF sampling data...";

    const cudaStream_t stream = vertices.stream;
    CHECK_EQ(vertices.stream, faces.stream);

    using SDFSamplingIndex = GPUMesh::SDFSamplingData::SDFSamplingIndex;

    const size_t numFaces = faces.size;
    const size_t numVertices = vertices.size;

    if (!numFaces)
        throw std::runtime_error("Cannot compute SDF sampling data. Mesh contains no faces!");

    const KernelSize sizesFaces = getKernelSize(numFaces);
    const KernelSize sizesVertices = getKernelSize(numVertices);

    GPUPointData triangleCenters(numFaces, stream);
    cu3dComputeTriangleCenters<<<sizesFaces.gridDim, sizesFaces.blockDim, 0, stream>>>(*this, triangleCenters);

    sdf_sampling_data = GPUMesh::SDFSamplingData {
        .smoothVertexNormals = GPUNormalData(numVertices, stream),
        // NOTE: kd-tree is being constructed here
        .sdf_index = SDFSamplingIndex::buildKDTree(triangleCenters),
        .sortedFaces = GPUTriangleData(numFaces, stream),
        .aabbs = GPUAABB {
            .min = GPUPointData(SDFSamplingIndex::numSegments, stream),
            .max = GPUPointData(SDFSamplingIndex::numSegments, stream)
        }
    };

    sdf_sampling_data.smoothVertexNormals.setZero();
    cu3dComputeSmoothVertexNormals<<<sizesFaces.gridDim, sizesFaces.blockDim, 0, stream>>>(*this);
    cu3dNormalizeNormals<<<sizesVertices.gridDim, sizesVertices.blockDim, 0, stream>>>(sdf_sampling_data.smoothVertexNormals);

    cu3dGatherTriangles<<<sizesFaces.gridDim, sizesFaces.blockDim, 0, stream>>>(faces, sdf_sampling_data.sdf_index.indirectionIDs, sdf_sampling_data.sortedFaces);

    {
        // compute AABBs for leaf nodes
        const KernelSize sizesDataPartitions = getKernelSize(SDFSamplingIndex::numDataPartitions);
        cu3dComputeAABBs<<<sizesDataPartitions.gridDim, sizesDataPartitions.blockDim, 0, stream>>>(*this, SDFSamplingIndex::numNodes, SDFSamplingIndex::numDataPartitions);
    }
    {
        // propagate up

        // TODO: use a single block and syncthreads between layers rather than multiple kernel calls?

        uint32_t numLastLayerNodes = SDFSamplingIndex::numLastLayerNodes;
        uint32_t numPreviousNodes = SDFSamplingIndex::numNodes-numLastLayerNodes;

        while (numLastLayerNodes > 0) {
            CHECK_GE(numPreviousNodes, 0);
            const KernelSize sizesLastLayerNodes = getKernelSize(numLastLayerNodes);
            cu3dPropagateAABBs<<<sizesLastLayerNodes.gridDim, sizesLastLayerNodes.blockDim, 0, stream>>>(*this, numPreviousNodes, numLastLayerNodes);
            numLastLayerNodes /= 2;
            numPreviousNodes -= numLastLayerNodes;
        }
    }
}

__device__ __forceinline__ void cu3dClosestPointOnTriangle(const Point3D* vertices, const Triangle* faces, const Normal3D* normals,
                                                           uint32_t triangleIndex, const Point3D pos,
                                                           float& closestSquaredDist, Point3D& closestPoint, Normal3D& closestNormal) {
    const Triangle t = faces[triangleIndex];
    const Point3D a = vertices[t.v1];
    const Point3D b = vertices[t.v2];
    const Vector3D ab = b-a;
    const Point3D c = vertices[t.v3];

    const Vector3D ac = c-a;
    const Vector3D bc = c-b;

    const Vector3D up = cross(ab, ac);
    const float normalization = 1.0f/norm(up);

    if (std::isinf(normalization))
        return;

    const Vector3D normal = up*normalization;

    // ----

    // point on the triangle's plane
    const float distPlane = dot(a-pos,normal);
    float squaredDist = distPlane*distPlane;
    // the distance will only get larger if we have to clip the point to the edges of the triangle, so skip early
    if (squaredDist >= closestSquaredDist)
        return;

    Point3D p = pos+normal*distPlane;
    Vector3D ap = p-a;

    // barycentric coordinates
    float baryB = dot(cross(ap, ac), normal)*normalization;
    float baryC = dot(cross(ab, ap), normal)*normalization;
    float baryA = 1.0f-baryB-baryC;

    // if outside, compute point on the edge and recompute barycentric coordinates
    if (baryB < 0) {
        // on edge AC
        ap = ac*max(0.0f, min(1.0f, dot(ac, ap)/squaredNorm(ac)));
        p = a+ap;

        squaredDist = squaredDistance(pos, p);
        if (squaredDist >= closestSquaredDist)
            return;

        baryB = 0.0f;
        baryC = dot(cross(ab, ap), normal)*normalization;
        baryA = 1.0f-baryC;
    }
    else if (baryC < 0) {
        // on edge AB
        ap = ab*max(0.0f, min(1.0f, dot(ab, ap)/squaredNorm(ab)));
        p = a+ap;

        squaredDist = squaredDistance(pos, p);
        if (squaredDist >= closestSquaredDist)
            return;

        baryC = 0.0f;
        baryB = dot(cross(ap, ac), normal)*normalization;
        baryA = 1.0f-baryB;
    }
    else if (baryA < 0) {
        // on edge BC
        Vector3D bp = p-b;
        bp = bc*max(0.0f, min(1.0f, dot(bc, bp)/squaredNorm(bc)));
        p = b+bp;

        squaredDist = squaredDistance(pos, p);
        if (squaredDist >= closestSquaredDist)
            return;

        baryA = 0.0f;
        baryC = dot(cross(ab, bp), normal)*normalization;
        baryB = 1.0f-baryC;
    }

    closestSquaredDist = squaredDist;
    closestPoint = p;

    const Normal3D nA = normals[t.v1];
    const Normal3D nB = normals[t.v2];
    const Normal3D nC = normals[t.v3];

    closestNormal = nA*baryA + nB*baryB + nC*baryC;

    if constexpr (CHECK_FOR_NANS)
    if (std::isnan(closestNormal.x)) {
        printf("invalid normal | baryA: %f, baryB: %f, baryC: %f\n", baryA, baryB, baryC);
        printf("nA (%u) | %f, %f, %f | nB (%u) | %f, %f, %f | nC (%u) | %f, %f, %f\n", t.v1, nA.x, nA.y, nA.z, t.v2, nB.x, nB.y, nB.z, t.v3, nC.x, nC.y, nC.z);
    }
}

__global__ void cu3dComputeSDFGridBruteForce(GPUMesh::ConstReference mesh, Point3D aabbMin, Point3D aabbMax, GPUFloatVoxelGrid::Reference sdf, GPUFloatVoxelGrid::Reference dotProduct) {
    const uint32_t x = blockIdx.x*blockDim.x+threadIdx.x;
    const uint32_t y = blockIdx.y*blockDim.y+threadIdx.y;
    const uint32_t z = blockIdx.z*blockDim.z+threadIdx.z;

    if (x >= sdf.shape.x || y >= sdf.shape.y || z >= sdf.shape.z)
        return;

    const uint32_t tid = z*sdf.shape.x*sdf.shape.y+y*sdf.shape.x+x;

    const Vector3D extents = aabbMax-aabbMin;
    const Vector3D voxelSize = {
        extents.x/static_cast<float>(sdf.shape.x),
        extents.y/static_cast<float>(sdf.shape.y),
        extents.z/static_cast<float>(sdf.shape.z),
    };

    const Vector3D offset {
        voxelSize.x*(static_cast<float>(x)+0.5f),
        voxelSize.y*(static_cast<float>(y)+0.5f),
        voxelSize.z*(static_cast<float>(z)+0.5f)
    };

    const Point3D pos = aabbMin + offset;

    float closestSquaredDist = std::numeric_limits<float>::infinity();
    Point3D closestPoint;
    Normal3D closestNormal;

    for (uint32_t i=0; i<mesh.num_faces; ++i) {
        cu3dClosestPointOnTriangle(mesh.vertices, mesh.faces, mesh.sdf_sampling_data.smoothVertexNormals, i, pos, closestSquaredDist, closestPoint, closestNormal);
    }

    if (std::isinf(closestSquaredDist)) {
        sdf.data[tid] = std::numeric_limits<float>::infinity();
        dotProduct.data[tid] = 0.0f;
        return;
    }

    const float closestDist = sqrt(closestSquaredDist);
    const Vector3D distVec = pos-closestPoint;
    const float closestDot = dot(distVec, closestNormal);

    const float dotNorm = 1.0f/(closestDist*norm(closestNormal));

    sdf.data[tid] = copysign(closestDist, closestDot);
    dotProduct.data[tid] = std::isinf(dotNorm) ? 0.0f : closestDot*dotNorm;

    if constexpr (CHECK_FOR_NANS)
    if (std::isnan(dotProduct.data[tid]))
        printf("x: %u, y: %u, z: %u | invalid dot product, dotNorm: %f, closestDist: %f, normalNorm: %f | normal.x: %f, normal.y: %f, normal.z: %f\n", x, y, z, dotNorm, closestDist, norm(closestNormal), closestNormal.x, closestNormal.y, closestNormal.z);
}

GPUSDF GPUMesh::computeSDFGridBruteForce(Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis) {
    computeSDFSamplingData();
    VLOG(3) << "Computing SDF values (brute force)...";

    const cudaStream_t stream = vertices.stream;
    CHECK_EQ(vertices.stream, faces.stream);

    GPUSDF sdf {
        .signedDistances = GPUFloatVoxelGrid{Shape3D{samplesPerAxis, samplesPerAxis, samplesPerAxis}, stream},
        .dotProducts = GPUFloatVoxelGrid{Shape3D{samplesPerAxis, samplesPerAxis, samplesPerAxis}, stream}
    };

    const KernelSize sizes = get3DKernelSize(samplesPerAxis);

    cu3dComputeSDFGridBruteForce<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this, aabbMin, aabbMax, sdf.signedDistances, sdf.dotProducts);

    return sdf;
}

__global__ void cu3dComputeSDFGridWithBVH(GPUMesh::ConstReference mesh, Point3D aabbMin, Point3D aabbMax, GPUFloatVoxelGrid::Reference sdf, GPUFloatVoxelGrid::Reference dotProduct) {
    const uint32_t x = blockIdx.x*blockDim.x+threadIdx.x;
    const uint32_t y = blockIdx.y*blockDim.y+threadIdx.y;
    const uint32_t z = blockIdx.z*blockDim.z+threadIdx.z;

    if (x >= sdf.shape.x || y >= sdf.shape.y || z >= sdf.shape.z)
        return;

    const uint32_t tid = z*sdf.shape.x*sdf.shape.y+y*sdf.shape.x+x;

    const Vector3D extents = aabbMax-aabbMin;
    const Vector3D voxelSize = {
        extents.x/static_cast<float>(sdf.shape.x),
        extents.y/static_cast<float>(sdf.shape.y),
        extents.z/static_cast<float>(sdf.shape.z),
    };

    const Vector3D offset {
        voxelSize.x*(static_cast<float>(x)+0.5f),
        voxelSize.y*(static_cast<float>(y)+0.5f),
        voxelSize.z*(static_cast<float>(z)+0.5f)
    };

    const Point3D pos = aabbMin + offset;

    float closestSquaredDist = std::numeric_limits<float>::infinity();
    Point3D closestPoint;
    Normal3D closestNormal;


    uint32_t currentNode = 0;
    uint32_t previousNode = 0;

    int32_t currentDepth = 0;

    while (true) {
        while (currentDepth < GPUMesh::SDFSamplingData::SDFSamplingIndex::maxDepth) {
            // traverse down to leaf node

            const uint32_t left = currentNode*2+1;
            const uint32_t right = currentNode*2+2;

            const Point3D leftAABBMin = mesh.sdf_sampling_data.aabbs.min.data[left];
            const Point3D leftAABBMax = mesh.sdf_sampling_data.aabbs.max.data[left];
            const Point3D rightAABBMin = mesh.sdf_sampling_data.aabbs.min.data[right];
            const Point3D rightAABBMax = mesh.sdf_sampling_data.aabbs.max.data[right];

            const Point3D closestLeft = {
                std::clamp(pos.x, leftAABBMin.x, leftAABBMax.x),
                std::clamp(pos.y, leftAABBMin.y, leftAABBMax.y),
                std::clamp(pos.z, leftAABBMin.z, leftAABBMax.z),
            };
            const Point3D closestRight = {
                std::clamp(pos.x, rightAABBMin.x, rightAABBMax.x),
                std::clamp(pos.y, rightAABBMin.y, rightAABBMax.y),
                std::clamp(pos.z, rightAABBMin.z, rightAABBMax.z),
            };

            float minDistSqrLeft = squaredDistance(pos, closestLeft);
            float minDistSqrRight = squaredDistance(pos, closestRight);

            const bool leftFirst = minDistSqrLeft < minDistSqrRight;

            // jointly traverse the tree within a warp
            const bool leftFirstVote = __any_sync(FULL_MASK, leftFirst);

            const uint32_t preferred = leftFirstVote ? left : right;
            const uint32_t alternative = leftFirstVote ? right : left;

            const bool wasPreferred = previousNode == preferred;
            const bool wasAlternative = previousNode == alternative;
            const bool skipAlternative = (leftFirst == leftFirstVote && closestSquaredDist < (leftFirstVote ? minDistSqrRight : minDistSqrLeft));

            // jointly traverse the tree within a warp
            const bool skipAlternativeVote = __all_sync(FULL_MASK, skipAlternative);
            const bool goUp = wasAlternative || (wasPreferred && skipAlternativeVote);
            previousNode = currentNode;

            if (goUp) {
                // already explored both child nodes
                if (currentDepth == 0) {
                    if (std::isinf(closestSquaredDist)) {
                        sdf.data[tid] = std::numeric_limits<float>::infinity();
                        dotProduct.data[tid] = 0.0f;
                        return;
                    }

                    const float closestDist = sqrt(closestSquaredDist);
                    const Vector3D distVec = pos-closestPoint;
                    const float closestDot = dot(distVec, closestNormal);

                    const float dotNorm = 1.0f/(closestDist*norm(closestNormal));

                    sdf.data[tid] = copysign(closestDist, closestDot);
                    dotProduct.data[tid] = std::isinf(dotNorm) ? 0.0f : closestDot*dotNorm;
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
            const uint32_t begin = mesh.sdf_sampling_data.sdf_index.segmentOffsets[currentNode];
            const uint32_t end = mesh.sdf_sampling_data.sdf_index.segmentOffsets[currentNode+1];

            for (uint32_t i=begin; i<end; ++i) {
                cu3dClosestPointOnTriangle(mesh.vertices, mesh.sdf_sampling_data.sortedFaces.data, mesh.sdf_sampling_data.smoothVertexNormals, i, pos, closestSquaredDist, closestPoint, closestNormal);
            }

            // traverse up
            previousNode = currentNode;
            currentNode = (currentNode-1)/2;
            --currentDepth;
        }
    }
}

GPUSDF GPUMesh::computeSDFGrid(Point3D aabbMin, Point3D aabbMax, uint32_t samplesPerAxis) {
    computeSDFSamplingData();
    VLOG(3) << "Computing SDF values (with BVH)...";

    const cudaStream_t stream = vertices.stream;
    CHECK_EQ(vertices.stream, faces.stream);

    GPUSDF sdf {
        .signedDistances = GPUFloatVoxelGrid{Shape3D{samplesPerAxis, samplesPerAxis, samplesPerAxis}, stream},
        .dotProducts = GPUFloatVoxelGrid{Shape3D{samplesPerAxis, samplesPerAxis, samplesPerAxis}, stream}
    };

    const KernelSize sizes = get3DKernelSize(samplesPerAxis);

    cu3dComputeSDFGridWithBVH<<<sizes.gridDim, sizes.blockDim, 0, stream>>>(*this, aabbMin, aabbMax, sdf.signedDistances, sdf.dotProducts);

    return sdf;
}

extern template struct cu3d::GPUKDTree<GPUMesh::SDFSamplingData::SDFSamplingIndex::maxDepth>;
