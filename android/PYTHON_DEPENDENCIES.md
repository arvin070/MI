# Android runtime dependencies

The entry point is `system.android_runtime.AndroidRuntime`. It constructs the
existing `system.build.build_system` with an injected Android ONNX inference
callable. This keeps the Python ONNX Runtime branch in `build_inference` inactive.

| Dependency | Packaging classification | Use |
| --- | --- | --- |
| `system`, `fusion`, `navigation`, `maps`, `trips`, `deploy`, `data.preprocessing` | Project Python source | Existing controller, navigation mathematics, calibration, preprocessing and persistence |
| Python standard library | Chaquopy CPython runtime | Includes `sqlite3`, `fcntl`, JSON, filesystem and timing support |
| NumPy | Android prebuilt native wheel | Existing numerical arrays and linear algebra |
| pandas | Android prebuilt native wheel | Existing stationary calibration rolling statistics; no replacement algorithm |
| `chaquopy-openblas`, `chaquopy-libcxx`, `chaquopy-libgfortran` | Android prebuilt native wheels | NumPy's BLAS, C++ and Fortran runtime support |
| `python-dateutil`, `six`, `pytz`, `tzdata` | Pure Python wheels / packaged timezone data | pandas transitive dependencies |
| ONNX Runtime | Android AAR with native libraries | Existing frozen model inference through the Java adapter |
| Python `onnxruntime`, `torch`, training/export tools | Not required by the injected runtime path | Not installed in the Android Python environment |

No required numerical package is replaced with a stub or another mathematical
implementation. Android native wheels must match CPython 3.11 and both declared
ABIs (`arm64-v8a`, `x86_64`). Resolved versions are pinned in `requirements-android.txt`.
