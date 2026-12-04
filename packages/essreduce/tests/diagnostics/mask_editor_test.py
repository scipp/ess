# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipp as sc

from ess.reduce.diagnostics.mask_editor import MaskEditor
from ess.reduce.masking import read_pixel_masks

pytestmark = pytest.mark.filterwarnings(
    r"ignore:Passing unrecognized arguments to super\(Toolbar\):DeprecationWarning"
)


@pytest.fixture
def widget_backend():
    previous_backend = plt.get_backend()
    plt.switch_backend("module://ipympl.backend_nbagg")
    try:
        yield
    finally:
        plt.close("all")
        plt.switch_backend(previous_backend)


def make_data(*, masks=None, edges=False) -> sc.DataArray:
    x = [0.0, 2.0, 4.0, 6.0] if edges else [0.0, 2.0, 4.0]
    y = [10.0, 20.0, 30.0] if edges else [10.0, 20.0]
    return sc.DataArray(
        sc.array(
            dims=["y", "x", "frame"],
            values=np.arange(12, dtype=float).reshape(2, 3, 2),
            unit="counts",
        ),
        coords={
            "x": sc.array(dims=["x"], values=x, unit="m"),
            "y": sc.array(dims=["y"], values=y, unit="m"),
            "frame": sc.array(dims=["frame"], values=[0, 1]),
        },
        masks=masks or {},
    )


def make_editor(data=None) -> MaskEditor:
    return MaskEditor(
        make_data() if data is None else data,
        horizontal="x",
        vertical="y",
        instrument="TEST",
        detector_name="bank_0",
    )


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_editor_updates_slice(edges) -> None:
    editor = make_editor(make_data(edges=edges))

    assert editor.slice_node().dims == ("y", "x")
    np.testing.assert_array_equal(editor.slice_node().values, [[0, 2, 4], [6, 8, 10]])

    editor.dim_sliders["frame"].slider.value = 1
    np.testing.assert_array_equal(editor.slice_node().values, [[1, 3, 5], [7, 9, 11]])


@pytest.mark.usefixtures("widget_backend")
def test_editor_rejects_grouped_input() -> None:
    with pytest.raises(ValueError, match="Expected a single DataArray"):
        make_editor(sc.DataGroup(bank=make_data()))


@pytest.mark.usefixtures("widget_backend")
def test_editor_rejects_conflicting_color_options() -> None:
    data = make_data()
    with pytest.raises(ValueError, match="both 'vmin' and 'cmin'"):
        MaskEditor(
            data,
            horizontal="x",
            vertical="y",
            instrument="TEST",
            detector_name="bank_0",
            vmin=1.0,
            cmin=2.0,
        )


@pytest.mark.usefixtures("widget_backend")
def test_editor_rejects_conflicting_log_options() -> None:
    with pytest.raises(ValueError, match="Only one of 'logc' and 'norm'"):
        MaskEditor(
            make_data(),
            horizontal="x",
            vertical="y",
            instrument="TEST",
            detector_name="bank_0",
            logc=True,
            norm="linear",
        )


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_mask_control_adds_mask(edges) -> None:
    editor = make_editor(make_data(edges=edges))
    control = editor.mask_control

    control.open_new_mask(None)
    control._new_mask_widget.name.value = "bad_pixels"
    control._new_mask_widget.dims["x"].value = True
    control.add_new_mask(None)

    assert "bad_pixels" in editor.masks
    assert editor.masks["bad_pixels"].dims == ("x",)
    assert "bad_pixels" in control.masks


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_mask_control_removes_mask(edges) -> None:
    mask = sc.zeros(sizes={"x": 3}, dtype="bool")
    editor = make_editor(make_data(masks={"bad_pixels": mask}, edges=edges))
    control = editor.mask_control

    control.remove_mask(None, "bad_pixels")
    assert "bad_pixels" not in editor.masks
    assert "bad_pixels" not in control.masks


@pytest.mark.usefixtures("widget_backend")
def test_mask_control_cancels_new_mask() -> None:
    editor = make_editor()
    control = editor.mask_control
    control.open_new_mask(None)
    control._new_mask_widget.name.value = "discarded"

    control.cancel_new_mask(None)

    assert "discarded" not in editor.masks
    assert control.add_new_mask_button in control.children


@pytest.mark.usefixtures("widget_backend")
def test_mask_control_requires_at_least_one_dimension() -> None:
    editor = make_editor()
    control = editor.mask_control
    control.open_new_mask(None)
    control._new_mask_widget.name.value = "empty"
    control.add_new_mask(None)
    assert "empty" not in editor.masks


@pytest.mark.usefixtures("widget_backend")
def test_mask_control_requires_unique_name() -> None:
    editor = make_editor()
    control = editor.mask_control
    control.open_new_mask(None)
    control._new_mask_widget.name.value = "first"
    control._new_mask_widget.dims["x"].value = True
    control.add_new_mask(None)
    control.open_new_mask(None)
    control._new_mask_widget.name.value = "first"
    control._new_mask_widget.dims["y"].value = True
    control.add_new_mask(None)
    assert list(editor.masks) == ["first"]


@pytest.mark.usefixtures("widget_backend")
def test_mask_control_selects_only_one_mask() -> None:
    editor = make_editor(
        make_data(masks={"first": sc.scalar(False), "second": sc.scalar(False)})
    )

    editor.mask_control.masks["first"].button.value = True
    editor.mask_control.masks["second"].button.value = True

    assert editor.mask_control.masks["second"].button.value
    assert not editor.mask_control.masks["first"].button.value


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_left_click_sets_nearest_pixel_in_selected_mask_only(edges) -> None:
    masks = {
        "first": sc.zeros(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
        "second": sc.zeros(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
    }
    editor = make_editor(make_data(masks=masks, edges=edges))
    editor.mask_control.masks["second"].button.value = True

    event = SimpleNamespace(
        inaxes=editor.fig.ax,
        button=1,
        xdata=2.8,
        ydata=19.0,
    )
    editor.toggle_mask(event)

    assert editor.masks["second"].values[1, 1, 0]
    assert not editor.masks["first"].values.any()


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_right_click_clears_mask_at_current_slice(edges) -> None:
    masks = {
        "first": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
        "second": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
    }
    editor = make_editor(make_data(masks=masks, edges=edges))
    editor.mask_control.masks["first"].button.value = True

    editor.toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=3, xdata=0.0, ydata=10.0)
    )
    assert not editor.masks["first"].values[0, 0, 0]
    assert not editor.masks["second"].values[0, 0, 0]
    assert editor.masks["first"].values[1, 1, 1]


@pytest.mark.usefixtures("widget_backend")
def test_mouse_click_ignores_non_left_right_button() -> None:
    editor = make_editor(
        make_data(
            masks={"first": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool")}
        )
    )
    editor.mask_control.masks["first"].button.value = True

    editor.toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=2, xdata=0.0, ydata=10.0)
    )
    assert editor.masks["first"].values.all()


@pytest.mark.usefixtures("widget_backend")
def test_mouse_click_ignores_event_outside_axes() -> None:
    editor = make_editor(
        make_data(
            masks={"first": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool")}
        )
    )
    editor.mask_control.masks["first"].button.value = True

    editor.toggle_mask(SimpleNamespace(inaxes=None, button=3, xdata=0.0, ydata=10.0))
    assert editor.masks["first"].values.all()


@pytest.mark.usefixtures("widget_backend")
def test_color_control_updates_limits() -> None:
    editor = make_editor()
    editor.color_control.vmin = 1.0
    editor.color_control.vmax = 8.0
    assert editor.fig.view.colormapper.cmin == 1.0
    assert editor.fig.view.colormapper.cmax == 8.0


@pytest.mark.usefixtures("widget_backend")
def test_color_control_toggles_normalization() -> None:
    editor = make_editor()
    editor.color_control.log_button.value = True
    assert editor.fig.view.colormapper.norm == "log"
    editor.color_control.log_button.value = False
    assert editor.fig.view.colormapper.norm == "linear"


@pytest.mark.usefixtures("widget_backend")
def test_fit_color_range_uses_visible_data() -> None:
    editor = make_editor()
    editor.fit_cmap_range()
    assert editor.color_control.vmin == 0.0
    assert editor.color_control.vmax == 10.0


@pytest.mark.usefixtures("widget_backend")
def test_save_masks_uses_detector_name_in_output(tmp_path) -> None:
    masks = {
        "first": sc.zeros(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
        "second": sc.zeros(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
    }
    editor = make_editor(make_data(masks=masks))
    editor.mask_control.masks["second"].button.value = True

    event = SimpleNamespace(
        inaxes=editor.fig.ax,
        button=1,
        xdata=2.8,
        ydata=19.0,
    )
    editor._toggle_mask(event)

    expected = editor.masks

    filename = tmp_path / "masks.nxs"
    editor.mask_control.filename_input.value = str(filename)
    editor.mask_control.save_button.click()

    assert filename.exists()
    from_file = read_pixel_masks([filename]).by_bank
    assert sc.identical(from_file["bank_0"], expected)
