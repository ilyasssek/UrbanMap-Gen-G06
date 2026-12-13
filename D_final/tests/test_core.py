import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urbanmap.hsv import HSVParams, road_mask_np, road_prob_np, road_prob_torch  # noqa: E402
from urbanmap.infer import translate  # noqa: E402
from urbanmap.losses import edge_loss, soft_cldice_loss, soft_skeleton, tversky_loss  # noqa: E402
from urbanmap.metrics import all_scores, bootstrap_ci, paired_bootstrap, pixel_scores, topology_scores  # noqa: E402
from urbanmap.models import UnetGenerator, UNetPlusGenerator, build_discriminator, build_generator  # noqa: E402

P = HSVParams()


def colour_img():
    im = np.full((32, 32, 3), (233, 229, 220), np.uint8)   # map background
    im[10:14] = (255, 255, 255)                              # white road
    im[:, 20:24] = (252, 214, 120)                           # yellow highway
    im[0:5, 0:5] = (200, 223, 172)                           # park
    return im


def test_hsv_numpy_torch_agree():
    im = colour_img()
    pn = road_prob_np(im, P)
    t = torch.from_numpy(im.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    pt = road_prob_torch(t, P)[0, 0].numpy()
    assert np.abs(pn - pt).max() < 1e-3


def test_hsv_hard_mask():
    m = road_mask_np(colour_img(), HSVParams(min_area=0, close_k=0))
    assert m[11, 2] and m[2, 21] and not m[2, 2] and not m[30, 5]


def test_hsv_differentiable():
    x = torch.zeros(1, 3, 16, 16, requires_grad=True)
    road_prob_torch(x, P).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_pixel_scores_edge_cases():
    z = np.zeros((8, 8), bool)
    assert pixel_scores(z, z)["iou"] == 1.0
    o = z.copy(); o[2, 2] = True
    assert pixel_scores(o, z)["iou"] == 0.0
    assert pixel_scores(o, o)["f1"] == 1.0


def test_topology_detects_break():
    gt = np.zeros((64, 64), bool); gt[30:33, 2:62] = True
    broken = gt.copy(); broken[:, 30:38] = False
    full = topology_scores(gt, gt, n_pairs=300)
    br = topology_scores(broken, gt, n_pairs=300)
    assert full["conn_recall"] == pytest.approx(1.0)
    assert br["conn_recall"] < 0.8 and br["ruptures"] >= 1
    assert full["false_road_len_px"] == 0


def test_false_roads():
    gt = np.zeros((64, 64), bool); gt[30:33, :] = True
    pred = gt.copy(); pred[:, 10:13] = True
    s = topology_scores(pred, gt)
    assert s["false_road_len_px"] > 30 and s["conn_precision"] <= 1.0


def test_bootstrap():
    m, lo, hi = bootstrap_ci(np.arange(100) / 100)
    assert lo < m < hi
    r = paired_bootstrap(np.ones(50), np.zeros(50))
    assert r["diff"] == 1.0 and r["p"] == 0.0


def test_cldice_and_grads():
    t = torch.zeros(1, 1, 32, 32); t[..., 15:18, :] = 1
    p = torch.full_like(t, 0.5, requires_grad=True)
    loss = soft_cldice_loss(p, t)
    loss.backward()
    assert 0 <= float(loss) <= 1 and torch.isfinite(p.grad).all()
    assert float(soft_cldice_loss(t, t)) < 0.05
    assert soft_skeleton(t).sum() < t.sum()
    assert float(tversky_loss(t, t)) < 1e-3


def test_edge_loss_zero_on_identity():
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    assert float(edge_loss(x, x)) == 0.0


@pytest.mark.parametrize("cfg", [dict(generator="unet_256"), dict(generator="unet_plus"),
                                 dict(generator="unet_plus", attention=False, aspp=False, residual=False)])
def test_generators_shape(cfg):
    G = build_generator(dict(cfg, ngf=8)).eval()
    with torch.no_grad():
        y = G(torch.zeros(1, 3, 256, 256))
    assert y.shape == (1, 3, 256, 256) and y.abs().max() <= 1


def test_discriminator_patch():
    D = build_discriminator(dict(ndf=8, spectral_d=True, norm_d="instance"))
    y = D(torch.zeros(2, 6, 256, 256))
    assert y.shape == (2, 1, 30, 30)  # 70x70 PatchGAN on 256 input


def test_tiled_translate_any_size():
    G = UNetPlusGenerator(ngf=8).eval()
    for shape in [(100, 140, 3), (300, 520, 3)]:
        out = translate(G, np.random.randint(0, 255, shape, np.uint8), tile=256, overlap=64)
        assert out.shape == shape


@pytest.mark.parametrize("wrap", [None, "netG", "state_dict"])
def test_load_legacy_checkpoint(tmp_path, wrap):
    from urbanmap.infer import load_generator
    G = build_generator(dict(generator="unet_256"))
    sd = {"module." + k: v for k, v in G.state_dict().items()} if wrap == "state_dict" else G.state_dict()
    torch.save(sd if wrap is None else {wrap: sd}, tmp_path / "old.pt")
    G2, cfg = load_generator(tmp_path / "old.pt", cfg_override={"generator": "unet_256"})
    assert cfg["load_report"]["missing"] == 0
    x = torch.randn(1, 3, 256, 256)
    G.eval()
    assert torch.allclose(G(x), G2(x), atol=1e-5)


def test_all_scores_runs():
    gt = np.zeros((64, 64), bool); gt[10:13, :] = True; gt[:, 40:43] = True
    s = all_scores(gt, gt)
    assert s["iou"] == 1 and s["conn_recall"] == pytest.approx(1.0)
