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

#ifndef CU3D_BASIC_STRUCTS_H
#define CU3D_BASIC_STRUCTS_H

#include <cstdint>

namespace cu3d {

struct Point3D {
    float x{}, y{}, z{};
};
struct Vector3D {
    float x{}, y{}, z{};
};
struct Normal3D {
    float x{}, y{}, z{};

    operator Vector3D() const {
        return Vector3D{x, y, z};
    }
};
struct Triangle {
    uint32_t v1{}, v2{}, v3{};
};

}

#endif
