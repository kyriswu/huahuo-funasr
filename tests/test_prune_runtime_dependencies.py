from importlib.util import cache_from_source
from pathlib import Path

from scripts.prune_runtime_dependencies import prune_runtime_dependencies


def test_prune_keeps_native_libraries_and_bytecode_without_source(tmp_path):
    def write(name, content=b"fixture"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    source = write("torch/example.py")
    cache = write(Path(cache_from_source(str(source))).relative_to(tmp_path))
    bytecode_only = write("torch/__pycache__/bytecode_only.cpython-311.pyc")
    cuda_library = write("torch/lib/libtorch_cuda.so")
    native_header = write("torch/include/runtime.h")
    test_fixture = write("numba/tests/example_data")
    other_test_fixture = write("torch/testing/runtime_checks.py")

    prune_runtime_dependencies(tmp_path)

    assert not cache.exists()
    assert not test_fixture.exists()
    for retained in (source, bytecode_only, cuda_library, native_header, other_test_fixture):
        assert retained.read_bytes() == b"fixture"
