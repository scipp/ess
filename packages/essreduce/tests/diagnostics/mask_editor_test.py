# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

from types import SimpleNamespace

import numpy as np
import pytest
import scipp as sc

from ess.reduce.diagnostics.mask_editor import MaskEditor, _mask_to_segments
from ess.reduce.masking import read_pixel_masks

pytestmark = pytest.mark.filterwarnings(
    r"ignore:Passing unrecognized arguments to super\(Toolbar\):DeprecationWarning"
)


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

    assert editor._slice_node().dims == ("y", "x")
    np.testing.assert_array_equal(editor._slice_node().values, [[0, 2, 4], [6, 8, 10]])

    editor.dim_sliders["frame"].slider.value = 1
    np.testing.assert_array_equal(editor._slice_node().values, [[1, 3, 5], [7, 9, 11]])


@pytest.mark.usefixtures("widget_backend")
def test_editor_rejects_grouped_input() -> None:
    with pytest.raises(ValueError, match="Expected a single DataArray"):
        make_editor(sc.DataGroup(bank=make_data()))


@pytest.mark.usefixtures("widget_backend")
def test_editor_rejects_conflicting_color_options() -> None:
    data = make_data()
    with pytest.raises(ValueError, match="both vmin and cmin"):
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
    with pytest.raises(ValueError, match="both logc and norm"):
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
def test_add_button_requires_at_least_one_dimension() -> None:
    control = make_editor().mask_control
    control.open_new_mask(None)
    new_mask = control._new_mask_widget
    new_mask.name.value = "empty"
    assert new_mask.add.disabled
    new_mask.dims["x"].value = True
    assert not new_mask.add.disabled


@pytest.mark.parametrize("name", ["", "a/b", "first"])
@pytest.mark.usefixtures("widget_backend")
def test_add_button_rejects_invalid_name(name: str) -> None:
    editor = make_editor(make_data(masks={"first": sc.scalar(False)}))
    control = editor.mask_control
    control.open_new_mask(None)
    new_mask = control._new_mask_widget
    new_mask.dims["x"].value = True
    new_mask.name.value = name
    assert new_mask.add.disabled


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
def test_click_sets_nearest_pixel_in_selected_mask_only(edges) -> None:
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
        ydata=21.0,
    )
    editor._toggle_mask(event)

    assert editor.masks["second"].values[1, 1, 0]
    assert not editor.masks["first"].values.any()


@pytest.mark.usefixtures("widget_backend")
@pytest.mark.parametrize("edges", [False, True])
def test_click_clears_mask_at_current_slice(edges) -> None:
    masks = {
        "first": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
        "second": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool"),
    }
    editor = make_editor(make_data(masks=masks, edges=edges))
    editor.mask_control.masks["first"].button.value = True

    editor._toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=1, xdata=0.0, ydata=10.0)
    )
    assert not editor.masks["first"].values[0, 0, 0]
    assert editor.masks["second"].values[0, 0, 0]
    assert editor.masks["first"].values[1, 1, 1]


@pytest.mark.usefixtures("widget_backend")
def test_mouse_click_ignores_non_left_button() -> None:
    editor = make_editor(
        make_data(
            masks={"first": sc.ones(sizes={"y": 2, "x": 3, "frame": 2}, dtype="bool")}
        )
    )
    editor.mask_control.masks["first"].button.value = True

    editor._toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=2, xdata=0.0, ydata=10.0)
    )
    assert editor.masks["first"].values.all()
    editor._toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=3, xdata=0.0, ydata=10.0)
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

    editor._toggle_mask(SimpleNamespace(inaxes=None, button=1, xdata=0.0, ydata=10.0))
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
    editor._fit_cmap_range()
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


@pytest.mark.usefixtures("widget_backend")
def test_masked_data_has_input_layout_and_edited_masks() -> None:
    data = make_data(masks={"old": sc.zeros(sizes={"x": 3}, dtype="bool")})
    data = data.transpose(["frame", "x", "y"]).copy()
    editor = MaskEditor(
        data, horizontal="x", vertical="y", instrument="TEST", detector_name="bank_0"
    )
    editor.mask_control.remove_mask(None, "old")
    editor.mask_control.open_new_mask(None)
    editor.mask_control._new_mask_widget.name.value = "new"
    editor.mask_control._new_mask_widget.dims["x"].value = True
    editor.mask_control.add_new_mask(None)

    result = editor.masked_data
    assert sc.identical(result.drop_masks("new"), data.drop_masks("old"))
    assert list(result.masks) == ["new"]
    # The result is a copy
    result.masks["new"].values[0] = True
    assert not editor.masks["new"].values.any()


@pytest.mark.usefixtures("widget_backend")
def test_click_on_non_uniform_bin_edges_selects_containing_bin() -> None:
    data = make_data(masks={"m": sc.zeros(sizes={"x": 3}, dtype="bool")}, edges=True)
    # Bin 0 spans [0, 1), bin 1 spans [1, 5)
    data.coords["x"] = sc.array(dims=["x"], values=[0.0, 1.0, 5.0, 6.0], unit="m")
    editor = make_editor(data)
    editor.mask_control.masks["m"].button.value = True

    editor._toggle_mask(
        SimpleNamespace(inaxes=editor.fig.ax, button=1, xdata=1.5, ydata=15.0)
    )
    np.testing.assert_array_equal(editor.masks["m"].values, [False, True, False])


@pytest.mark.usefixtures("widget_backend")
def test_removing_mask_marks_masks_as_not_saved(tmp_path) -> None:
    editor = make_editor(make_data(masks={"first": sc.scalar(False)}))
    control = editor.mask_control
    control.filename_input.value = str(tmp_path / "masks.nxs")
    control.save_button.click()
    assert control.save_button.description == "All masks saved✓"

    control.remove_mask(None, "first")
    assert control.save_button.description == "Not saved"


def test_mask_to_segments_outlines_masked_cells() -> None:
    # Single masked cell at row 0, column 1 of a 2x3 grid
    mask = np.array([[False, True, False], [False, False, False]])
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 10.0, 20.0])
    segments = _mask_to_segments(mask, x, y)
    as_set = {tuple(map(tuple, s)) for s in segments}
    assert as_set == {
        ((1.0, 0.0), (2.0, 0.0)),  # bottom
        ((1.0, 10.0), (2.0, 10.0)),  # top
        ((1.0, 0.0), (1.0, 10.0)),  # left
        ((2.0, 0.0), (2.0, 10.0)),  # right
    }


def test_mask_to_segments_empty_mask_has_no_segments() -> None:
    segments = _mask_to_segments(
        np.zeros((2, 3), dtype=bool), np.arange(4.0), np.arange(3.0)
    )
    assert segments.shape == (0, 2, 2)
