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

#ifndef CU3D_PRNG_CUH
#define CU3D_PRNG_CUH

#include <cu3d/utils.cuh>
#include <cu3d/gpu_structs.cuh>

#include <curand.h>

#include <cstddef>

namespace cu3d {

struct PRNG {
    mutable curand_generator_unique_ptr curandGenerator;

    void init(cudaStream_t stream) {
        if (curandGenerator) {
            CHECK_CURAND(curandSetStream(curandGenerator.get(), stream));
            return;
        }

        curandGenerator_t temp;
        CHECK_CURAND(curandCreateGenerator(&temp, curandRngType::CURAND_RNG_PSEUDO_MT19937));
        curandGenerator.reset(temp);

        CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(curandGenerator.get(), 42ULL));
        CHECK_CURAND(curandSetStream(curandGenerator.get(), stream));

        VLOG(3) << "cuRAND initialized.";
    }

    GPUFloatData generateUniform(size_t num, cudaStream_t stream) {
        init(stream);

        GPUFloatData result(num, stream);

        CHECK_CURAND(curandGenerateUniform(curandGenerator.get(), result, result.size));

        return result;
    }

};

}

#endif
