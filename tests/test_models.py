import pytest
import torch

from dense_perception.models import MODELS, TASKS_OF, build_model

SMALL = dict(encoder="resnet18", pretrained=False, num_bins=16)


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_backward(name):
    tasks = TASKS_OF.get(name, ("semseg", "depth"))
    model = build_model(name, tasks, num_classes=19, **SMALL)
    rgb = torch.randn(2, 3, 64, 128)
    out = model(rgb)
    assert set(out) == set(tasks)
    if "semseg" in out:
        assert out["semseg"].shape == (2, 19, 64, 128)
    if "depth" in out:
        assert out["depth"].shape == (2, 1, 64, 128)
        assert (out["depth"] > 0).all()
    sum(v.float().mean() for v in out.values()).backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


@pytest.mark.parametrize("tasks", [("semseg",), ("depth",), ("semseg", "depth")])
def test_deeplab_task_subsets(tasks):
    out = build_model("deeplabv3p", tasks, 19, **SMALL)(torch.randn(2, 3, 64, 64))
    assert set(out) == set(tasks)


def test_bottleneck_encoder():
    model = build_model("deeplabv3p_multitask", ("semseg", "depth"), 19, encoder="resnet50", pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out["semseg"].shape == (2, 19, 64, 64)


def test_task_mismatch_rejected():
    with pytest.raises(ValueError):
        build_model("hybrid", ("semseg",), 19, **SMALL)
