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

#include <cu3d/cpu_structs.h>

#include <glog/logging.h>

#include <stdexcept>
#include <string>
#include <fstream>
#include <filesystem>

using namespace cu3d;

CPUMesh CPUMesh::loadObj(const std::filesystem::path& filename) {
    std::ifstream file{filename};
    file.exceptions(std::ios::badbit);
    std::string buffer;

    if (!file)
        throw std::runtime_error("failed to open the OBJ file "+filename.string()+" for reading.");

    CPUMesh mesh;

    while (file) {
        std::getline(file, buffer);

        if (buffer.empty() || buffer.starts_with("#"))
            continue;

        std::istringstream in{buffer};
        char type, subtype;
        in >> std::noskipws >> type >> subtype >> std::skipws;

        auto check = [&]() -> void {
            if (!in)
                throw std::runtime_error("failed to parse the OBJ file " + filename.string()
                                         + "\ncurrent line:\n" + buffer);
        };

        if (type == 'v') {
            if (subtype == 't' || subtype == 'n');
            else if (subtype == ' ' || subtype == '\t') {
                Point3D v;
                in >> v.x >> v.y >> v.z;
                check();

                mesh.vertices.push_back(v);
            }
        }
        else if (type == 'f') {
            Triangle t;

            auto readIndices = [&](uint32_t& v) -> void {
                in >> v;
                --v;

                if (in) {
                    // texture coordinate and vertex normal id (currently unused)
                    if (in.peek() == '/') {
                        in.ignore();
                        if (in.peek() != '/') {
                            uint32_t vt;
                            in >> vt;
                        }
                        if (in.peek() == '/') {
                            in.ignore();
                            uint32_t vn;
                            in >> vn;
                        }
                    }
                    in.clear();
                }
            };

            readIndices(t.v1);
            readIndices(t.v2);
            readIndices(t.v3);
            check();

            while (in) {
                mesh.faces.push_back(t);

                t.v2 = t.v3;
                readIndices(t.v3);
            }
        }
    }

    file.close();

    VLOG(1) << "Loaded OBJ file: " << filename << " containing " << mesh.vertices.size()
            << " vertices and " << mesh.faces.size() << " faces.";

    return mesh;
}

void CPUMesh::saveOBJ(const std::filesystem::path& filename) const {
    std::ofstream file{filename};

    if (!file)
        throw std::runtime_error("failed to open the OBJ file "+filename.string()+" for writing.");

    for (const Point3D& v : vertices)
        file << "v " << v.x << ' ' << v.y << ' ' << v.z << '\n';

    file << "s off\n";

    for (const Triangle& t : faces)
        file << "f " << t.v1+1 << ' ' << t.v2+1 << ' ' << t.v3+1 << '\n';

    VLOG(1) << "Stored OBJ file: " << filename << " containing " << vertices.size()
            << " vertices and " << faces.size() << " faces.";
}

void CPUPointCloud::saveOBJ(const std::filesystem::path& filename) const {
    std::ofstream file{filename};

    if (!file)
        throw std::runtime_error("failed to open the OBJ file "+filename.string()+" for writing.");

    for (const Point3D& v : vertices)
        file << "v " << v.x << ' ' << v.y << ' ' << v.z << '\n';

    for (const Normal3D& n : normals)
        file << "vn " << n.x << ' ' << n.y << ' ' << n.z << '\n';

    VLOG(1) << "Stored OBJ file: " << filename << " containing " << vertices.size()
            << " vertices and " << normals.size() << " normals.";
}
