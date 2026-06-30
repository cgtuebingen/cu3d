# CU3D

A small CUDA 3D library with Python bindings via nanobind.
Efficiently evaluates point-cloud based metrics and computes signed distance fields using CUDA.
Nearest neighbor lookups are accelerated using dual kd-trees for point to point neighborhoods and BVHs for signed distance fields.

CU3D can either be used as a pure C++/CUDA library or via its Python bindings.

## Installing the Python module

Requires C++ 20 support in CUDA, i.e. CUDA Toolkit >= 12.

Requires [glog](https://github.com/google/glog) for logging and internal sanity checks.

The python module is compiled and installed via py-build-cmake.

```bash
# make sure your CUDA Toolkit is up-to-date
nvcc --version
# ==> should be at least version 12

# make sure pip is up-to-date
python3 -m pip install --user --upgrade pip
# install the cu3d python package
python3 -m pip install --user .
```
