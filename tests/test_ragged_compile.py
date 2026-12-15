"""Compile both GPU programs offline using the pinned Linux Triton toolchain."""
import os

import pytest

triton = pytest.importorskip("triton")


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="JIT compilation disabled")
@pytest.mark.parametrize("arch", [80, 86, 89])
def test_compile_ragged(arch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from src.kernel_ragged import _merge, _partials

    def compile_kernel(fn, types, **constants):
        signature = dict(zip(fn.arg_names, types.split()))
        signature.update({name: "constexpr" for name in constants})
        src = ASTSource(fn, signature=signature, constexprs=constants)
        kernel = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_stages": 1})
        assert kernel.asm["cubin"]

    compile_kernel(_partials, "*fp16 *fp16 *fp16 *i32 *i32 *fp32 *fp32 fp32",
                   WIDTH=250, PAGE=16, KV=2, GROUP=6, D=128, TILE=128)
    compile_kernel(_merge, "*fp32 *fp32 *i32 *fp16", HEADS=12, D=128, LANES=16)
