import pytest

import thor
from thor.physical import Expression as ex, Outputs


def test_kernel_fusion_is_on_unless_set_off():
    network = thor.Network("kernel_fusion_default")
    assert network.is_kernel_fusion_enabled()
    network.set_kernel_fusion_enabled(False)
    assert not network.is_kernel_fusion_enabled()
    network.set_kernel_fusion_enabled(True)
    assert network.is_kernel_fusion_enabled()


def test_gradient_streams_are_on_unless_set_off():
    network = thor.Network("gradient_streams_default")
    assert network.is_gradient_streams_enabled()
    network.set_gradient_streams_enabled(False)
    assert not network.is_gradient_streams_enabled()
    network.set_gradient_streams_enabled(True)
    assert network.is_gradient_streams_enabled()


def test_kernel_fusion_takes_a_bool():
    network = thor.Network("kernel_fusion_bad")
    with pytest.raises(TypeError):
        network.set_kernel_fusion_enabled("off")


def test_an_expression_opts_out_of_kernel_fusion():
    outputs = ex.outputs({"y": ex.relu(ex.input("x"))})
    assert "kernel_fusion_opted_out" not in outputs.to_json()
    opted_out = outputs.without_kernel_fusion()
    assert "kernel_fusion_opted_out" in opted_out.to_json()
    # Kept by a save and a load, and the outputs it was asked of are as they were.
    assert "kernel_fusion_opted_out" in Outputs.from_json(opted_out.to_json()).to_json()
    assert "kernel_fusion_opted_out" not in outputs.to_json()


def test_fp8_is_promoted_between_fused_kernels_unless_set_off():
    network = thor.Network("fp8_promoted_default")
    assert network.is_fp8_promoted_between_fused_kernels()
    network.set_fp8_promoted_between_fused_kernels(False)
    assert not network.is_fp8_promoted_between_fused_kernels()
