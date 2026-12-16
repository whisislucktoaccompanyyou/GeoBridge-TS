import pytest
import torch

from model.method_suite import (
    MODEL_REGISTRY,
    RGBEncoder,
    RGBUNet,
    RSFConv2d,
    RSFConvUNet,
    SharedEncoderHeads,
    StructureAuxUNet,
    WNet,
    build_method_model,
    d4_transform,
    primary_logits,
    transfer_encoder_weights,
)


def test_rsf_convolution_is_equivariant_to_square_symmetries():
    torch.manual_seed(12)
    layer = RSFConv2d(2, 3, kernel_size=3, padding=1).eval()
    image = torch.randn(2, 2, 13, 13)
    expected = layer(image)
    for reflected in (False, True):
        for turns in range(4):
            transformed = layer(d4_transform(image, turns, reflected))
            target = d4_transform(expected, turns, reflected)
            torch.testing.assert_close(transformed, target, rtol=1e-5, atol=1e-6)


def test_rsf_fourier_steering_and_gradients():
    torch.manual_seed(42)
    layer = RSFConv2d(2, 3, kernel_size=5).double()
    torch.testing.assert_close(layer.basis @ layer.basis.T, torch.eye(25, dtype=torch.double),
                               rtol=1e-6, atol=1e-6)
    image = torch.randn(2, 2, 9, 9, dtype=torch.float64, requires_grad=True)
    output = layer(image)
    bank = layer.responses(image, 1)
    rotated = layer.responses(d4_transform(image, 1), 1)
    for k in range(4):
        torch.testing.assert_close(rotated[:, (k+1) % 4], d4_transform(bank[:, k], 1))
    for grad in torch.autograd.grad(output.square().mean(), (image, layer.coefficients, layer.bias)):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_rsf_scale_covariance_on_overlapping_dilations():
    layer = RSFConv2d(2, 3, kernel_size=3, bias=False).double()
    x = torch.randn(2, 2, 13, 13, dtype=torch.double)
    def double_resolution(t):
        return t.repeat_interleave(2, -2).repeat_interleave(2, -1)
    small = layer.responses(x, 1)
    large = layer.responses(double_resolution(x), 2)
    torch.testing.assert_close(large, double_resolution(small))
    assert not torch.allclose(layer.responses(x, 2), small)


def test_rsf_convolution_rejects_non_square_maps():
    with pytest.raises(ValueError, match="square"):
        RSFConv2d(1, 1)(torch.randn(1, 1, 8, 9))


def test_rsf_unet_preserves_equivariance_and_checks_patch_size():
    torch.manual_seed(8)
    model = RSFConvUNet(base_channels=2, depth=2).eval()
    image = torch.randn(1, 3, 16, 16)
    output = model(image)
    transformed = model(d4_transform(image, 1, True))
    torch.testing.assert_close(transformed, d4_transform(output, 1, True), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="divisible"):
        model(torch.randn(1, 3, 18, 18))


def test_wnet_produces_two_supervised_logits():
    model = WNet(base_channels=2, depth=2)
    image = torch.rand(1, 3, 16, 16)
    output = model(image)
    assert set(output) == {"logits", "stage1_logits"}
    assert output["logits"].shape == output["stage1_logits"].shape == (1, 1, 16, 16)
    (output["logits"].mean() + output["stage1_logits"].mean()).backward()
    assert model.stage1.head.weight.grad is not None
    assert model.stage2.head.weight.grad is not None


def test_dual_heads_and_structure_head_have_expected_outputs():
    image = torch.rand(1, 3, 16, 16)
    dual = SharedEncoderHeads(base_channels=2, depth=2)(image)
    assert set(dual) == {"human_logits", "pseudo_logits"}
    assert all(t.shape == (1, 1, 16, 16) for t in dual.values())
    aux = StructureAuxUNet(base_channels=2, depth=2, structure_channels=3)(image)
    assert aux["logits"].shape == (1, 1, 16, 16)
    assert aux["structure_logits"].shape == (1, 3, 16, 16)
    assert primary_logits(dual).shape == (1, 1, 16, 16)
    assert primary_logits(aux).shape == (1, 1, 16, 16)


def test_dual_and_single_human_paths_match_with_no_unused_parameters():
    image = torch.rand(1, 3, 16, 16)
    torch.manual_seed(17)
    single = build_method_model("dual_head_single", base_channels=2, depth=2)
    torch.manual_seed(17)
    dual = build_method_model("dual_head", base_channels=2, depth=2)
    solo, both = single(image), dual(image)
    assert set(solo) == {"human_logits"}
    torch.testing.assert_close(primary_logits(solo), primary_logits(both))
    for model, outputs in ((single, solo), (dual, both)):
        assert model.human_head is model.shared.head
        sum(value.mean() for value in outputs.values()).backward()
        assert all(p.grad is not None for p in model.parameters())


def test_encoder_state_transfers_strictly_and_factory_has_study_ids():
    source = RGBEncoder(base_channels=2, depth=2)
    target = RGBUNet(base_channels=2, depth=2)
    record = transfer_encoder_weights(source, target)
    assert record["strict"] is True
    assert source.state_dict().keys() == target.encoder_state_dict().keys()
    assert torch.equal(source.encoders[0].layers[0].weight,
                       target.encoder.encoders[0].layers[0].weight)
    required = {
        "manual_baseline", "patch_rsf", "patch_unet", "wnet_gamma", "wnet_no_gamma",
        "pseudo_pretrain", "ssl_pretrain", "dual_head", "dual_head_single",
        "style_kaggle", "style_off", "structure_aux", "structure_off",
    }
    assert required == MODEL_REGISTRY.keys()
    assert isinstance(build_method_model("patch_rsf", base_channels=2, depth=1), torch.nn.Module)
