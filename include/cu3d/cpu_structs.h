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

#ifndef CU3D_CPU_STRUCTS_H
#define CU3D_CPU_STRUCTS_H

#include <cu3d/basic_structs.h>

#include <vector>
#include <filesystem>

namespace cu3d {

struct CPUMesh {
    std::vector<Point3D> vertices;
    std::vector<Triangle> faces;

    static CPUMesh loadObj(const std::filesystem::path& filename);
    void saveOBJ(const std::filesystem::path& filename) const;
};

struct CPUPointCloud {
    std::vector<Point3D> vertices;
    std::vector<Normal3D> normals;

    void saveOBJ(const std::filesystem::path& filename) const;
};

}

#endif
