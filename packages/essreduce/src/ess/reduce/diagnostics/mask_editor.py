# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

from collections.abc import Callable, Iterable
from functools import partial
from io import BytesIO
from typing import Any, Literal

import ipywidgets as ipw
import matplotlib as mpl
import numpy as np
import plopp as pp
import scipp as sc
from matplotlib.backend_bases import MouseEvent
from matplotlib.collections import LineCollection
from PIL import Image
from plopp.core.typing import FigureLike
from plopp.core.utils import coord_as_bin_edges
from plopp.graphics.bbox import axis_bounds

from ..masking import write_pixel_masks
from .utils import check_interactive_backend, find_bin_index

BUTTON_STYLE = {"width": "3.0em"}
THIN_BUTTON_STYLE = {'width': '1.23em', 'padding': '0px'}


class MaskWidget(ipw.HBox):
    def __init__(self, name: str, dims: Iterable[str], on_delete: Callable):
        """
        Widget representing a single mask with a toggle button and a delete button.
        """
        self.name = name
        self.dims = dims
        self.button = ipw.ToggleButton(
            description=self.name,
            layout={'width': 'max-content'},
            tooltip=f"({', '.join(self.dims)})",
        )
        self.delete = ipw.Button(
            icon='times',
            tooltip='Remove mask',
            layout=THIN_BUTTON_STYLE,
        )
        self.delete.on_click(partial(on_delete, mask_name=self.name))
        super().__init__([self.button, self.delete], layout={'padding': '0 10px 0 0'})


class EditableMaskWidget(ipw.HBox):
    def __init__(self, dims: Iterable[str], existing_masks: Iterable[str]):
        """
        Widget for creating a new mask with a name and selectable dimensions.
        """
        self.name = ipw.Text(value='', layout={'width': '10em'})
        self._existing_masks = existing_masks
        self.dims = {
            dim: ipw.Checkbox(
                description=dim,
                indent=False,
                value=False,
                layout={'width': 'max-content'},
            )
            for dim in dims
        }
        self.add = ipw.Button(
            icon='check',
            layout=THIN_BUTTON_STYLE,
            tooltip='Add mask',
        )
        self.add.style.button_color = 'lightgreen'
        self.cancel = ipw.Button(
            icon='times',
            layout=THIN_BUTTON_STYLE,
            tooltip='Cancel',
            button_style='danger',
        )
        self.name.observe(self._validate_inputs, 'value')
        for check in self.dims.values():
            check.observe(self._validate_inputs, 'value')
        self._validate_inputs(None)

        super().__init__(
            [self.name, *self.dims.values(), self.add, self.cancel],
            layout={'border': '1px solid black'},
        )

    def reset(self) -> None:
        """
        Reset the widget to its initial state.
        """
        self.name.value = ''
        for check in self.dims.values():
            check.value = False

    @property
    def selected_dims(self) -> list[str]:
        """
        Return the list of selected dimensions.
        """
        return [dim for dim, check in self.dims.items() if check.value]

    def _validate_inputs(self, _: dict | None) -> None:
        """
        Validate the input for the new mask editor.
        Updates the state of the add button based on the validity of the inputs.
        """
        disabled = False
        name = self.name.value
        if not name:
            disabled = True
            reason = "Name cannot be empty"
        if not any(check.value for check in self.dims.values()):
            disabled = True
            reason = "At least one dimension must be selected"
        if "/" in name:
            disabled = True
            reason = "Name cannot contain '/'"
        if name in self._existing_masks:
            disabled = True
            reason = "Name already exists"
        self.add.disabled = disabled

        if disabled:
            self.add.tooltip = reason
            self.name.tooltip = reason
        else:
            self.add.tooltip = "Add mask"
            self.name.tooltip = ""


class MaskControl(ipw.HBox, ipw.ValueWidget):
    def __init__(
        self,
        masks: dict[str, Iterable[str]],
        dims: Iterable[str],
        on_add_mask: Callable,
        on_remove_mask: Callable,
    ):
        """
        Widget for controlling masking options.

        Parameters
        ----------
        masks:
            Dictionary mapping mask names to their associated dimensions.
        dims:
            Iterable of all possible dimensions.
        on_add_mask:
            Callback function to be called when a new mask is added.
        on_remove_mask:
            Callback function to be called when a mask is removed.
        """
        self.dims = dims
        self.on_add_mask = on_add_mask
        self.on_remove_mask = on_remove_mask

        self.masks = {
            name: MaskWidget(name, mdims, on_delete=self.remove_mask)
            for name, mdims in masks.items()
        }
        for widget in self.masks.values():
            widget.button.observe(self.sync, names='value')

        self.add_new_mask_button = ipw.Button(
            icon='plus',
            tooltip='Add new mask',
            layout=BUTTON_STYLE,
        )
        self.add_new_mask_button.style.button_color = 'lightgreen'

        self.filename_input = ipw.Text(value='', layout={"width": "150px"})
        self.save_button = ipw.Button(
            description="",
            icon='save',
            disabled=True,
            tooltip="Enter a filename to save",
        )
        self.filename_input.observe(self._set_save_button_state, names='value')

        self.add_new_mask_button.on_click(self.open_new_mask)
        self._new_mask_widget = EditableMaskWidget(
            dims=self.dims, existing_masks=self.masks
        )
        self._new_mask_widget.add.on_click(self.add_new_mask)
        self._new_mask_widget.cancel.on_click(self.cancel_new_mask)

        self.main_label = ipw.HTML(value="Masks: &nbsp;")

        super().__init__(self._make_children())

    def _make_children(self, include_new_mask: bool = False) -> list:
        return [
            self.main_label,
            *self.masks.values(),
            self._new_mask_widget if include_new_mask else self.add_new_mask_button,
            ipw.HTML(value="&nbsp;&nbsp;"),
            self.filename_input,
            self.save_button,
        ]

    def sync(self, change: dict) -> None:
        """
        Synchronize the state of the mask buttons, ensuring only one mask is selected
        at a time.
        """
        if not change["new"]:
            self.value = None
            return
        mask_toggled = change["owner"].description
        for name in [key for key in self.masks.keys() if key != mask_toggled]:
            if self.masks[name].button.value:
                self.masks[name].button.value = False
        self.value = mask_toggled

    @property
    def selected(self) -> str | None:
        """
        Return the name of the currently selected mask, or None if no mask is selected.
        """
        for name, widget in self.masks.items():
            if widget.button.value:
                return name
        return None

    def on_save(self, callback: callable) -> None:
        """
        Register a callback to be called when the save button is clicked.
        """
        self.save_button.on_click(callback)

    def open_new_mask(self, _) -> None:
        """
        Open the new mask editor, allowing the user to create a new mask.
        """
        self._new_mask_widget.reset()
        self.children = self._make_children(include_new_mask=True)

    def _validate_new_mask(self) -> bool:
        """
        Validate the input for the new mask editor.
        Returns True if the new mask is valid, False otherwise.
        """
        name = self._new_mask_widget.name.value
        if not name:
            return False
        if not any(check.value for check in self._new_mask_widget.dims.values()):
            return False
        if name in self.masks:
            return False
        return True

    def add_new_mask(self, _) -> None:
        """
        Add a new mask based on the input from the new mask editor.
        """
        if not self._validate_new_mask():
            return
        name = self._new_mask_widget.name.value
        new_mask = MaskWidget(
            name=name,
            dims=self._new_mask_widget.selected_dims,
            on_delete=self.remove_mask,
        )
        new_mask.button.observe(self.sync, names='value')
        self.masks[name] = new_mask
        self.children = self._make_children()
        self.on_add_mask(name=new_mask.name, dims=new_mask.dims)
        # Select the newly added mask
        new_mask.button.value = True
        self.set_status("outdated")

    def cancel_new_mask(self, _) -> None:
        """
        Cancel the creation of a new mask and revert to the main mask editor view.
        """
        self.children = self._make_children()

    def remove_mask(self, _, mask_name: str) -> None:
        """
        Remove an existing mask by its name.
        """
        self.masks[mask_name].button.unobserve(self.sync, names='value')
        del self.masks[mask_name]
        self.children = self._make_children()
        self.on_remove_mask(name=mask_name)

    def set_status(self, status: str) -> None:
        """
        Set the status message for the save button.
        """
        styles = {
            "success": {"description": "All masks saved✓", "color": "#04aa6d"},
            "outdated": {"description": "Not saved", "color": "#ff6600"},
            "error": {"description": "Save failed!", "color": "red"},
        }
        self.save_button.description = styles[status]["description"]
        self.save_button.style = {
            'text_color': styles[status]["color"],
            'font_weight': 'bold',
        }

    def _set_save_button_state(self, change) -> None:
        """
        Enable or disable the save button based on the given change.
        """
        self.save_button.disabled = not bool(change['new'])
        if self.save_button.disabled:
            self.save_button.tooltip = "Enter a filename to save"
        else:
            self.save_button.tooltip = ""


class ColorControl(ipw.HBox):
    def __init__(self, cmap: str, log: bool = False):
        """
        The color control widget allows controlling the color scale limits and toggling
        logarithmic scaling.

        Parameters
        ----------
        cmap:
            The colormap in use.
        log:
            Whether to enable logarithmic scaling initially, by default ``False``.
        """
        self._vmin = ipw.Text(
            description='Min:',
            layout={'width': '100px'},
            style={"description_width": 'initial'},
            continuous_update=False,
        )
        self._vmax = ipw.Text(
            description='Max:',
            layout={'width': '100px'},
            style={"description_width": 'initial'},
            continuous_update=False,
        )
        self.log_button = ipw.ToggleButton(
            description="log", layout=BUTTON_STYLE, value=log
        )
        self.fit_button = ipw.Button(
            icon="arrows-alt-v", tooltip="Autoscale", layout=THIN_BUTTON_STYLE
        )

        # Make a tiny image of the current color scale
        img = np.linspace(0, 1, 70).reshape(1, -1)
        img = (mpl.colormaps[cmap](img)[:, :, :3] * 255).astype(np.uint8)
        pil_img = Image.fromarray(img).resize((70, 20))
        buffer = BytesIO()
        pil_img.save(buffer, format='PNG')
        self.label = ipw.Image(
            value=buffer.getvalue(),
            format='png',
            width=70,
            height=20,
            layout={"padding": "0px 5px 0px 0px"},
        )

        super().__init__(
            [self.label, self._vmin, self._vmax, self.log_button, self.fit_button],
            layout={'border': '1px solid black', 'padding': '0px 10px 0px 0px'},
        )

    def on_limit_change(self, callback: Callable) -> None:
        """
        Register a callback to be called when the color scale limits are changed.
        """
        self._vmin.observe(callback, names='value')
        self._vmax.observe(callback, names='value')

    def on_log_toggle(self, callback: Callable) -> None:
        """
        Register a callback to be called when the logarithmic toggle button is clicked.
        """
        self.log_button.observe(callback, names='value')

    def on_fit_click(self, callback: Callable) -> None:
        """
        Register a callback to be called when the fit button is clicked.
        """
        self.fit_button.on_click(callback)

    @property
    def vmin(self) -> float | None:
        """
        Get the current minimum value of the color scale.
        """
        try:
            return float(self._vmin.value)
        except ValueError:
            return None

    @vmin.setter
    def vmin(self, value: float | None) -> None:
        """
        Set the minimum value of the color scale.
        """
        if value is not None:
            self._vmin.value = str(value)

    @property
    def vmax(self) -> float | None:
        """
        Get the current maximum value of the color scale.
        """
        try:
            return float(self._vmax.value)
        except ValueError:
            return None

    @vmax.setter
    def vmax(self, value: float | None) -> None:
        """
        Set the maximum value of the color scale.
        """
        if value is not None:
            self._vmax.value = str(value)


class DimSlider(ipw.HBox, ipw.ValueWidget):
    def __init__(self, sizes: dict[str, int], dim: str):
        """
        The DimSlider widget is used to control at which index to slice a particular
        dimension of a data array.

        Parameters
        ----------
        sizes:
            A dictionary mapping dimension names to their sizes.
        dim:
            The dimension this slider controls.
        """
        self._sizes = sizes
        self._dim = dim

        if dim not in self._sizes:
            slider_max = None
            disabled = True
        else:
            slider_max = self._sizes[dim] - 1
            disabled = False

        self.slider = ipw.IntSlider(
            description=f"{dim} ",
            min=0,
            max=slider_max,
            value=0,
            style={"description_width": "initial"},
            disabled=disabled,
        )
        self.prev = ipw.Button(
            icon="chevron-left",
            tooltip="Move slider left",
            disabled=True,
            layout=THIN_BUTTON_STYLE,
        )
        self.next = ipw.Button(
            icon="chevron-right",
            tooltip="Move slider right",
            layout=THIN_BUTTON_STYLE,
            disabled=disabled,
        )
        self.value = (self.dim, None if disabled else self.slider.value)

        self.slider.observe(self._on_subwidget_change, names='value')
        self.slider.observe(self._update_navigation_status, names='value')
        self.prev.on_click(
            lambda _: setattr(self.slider, 'value', self.slider.value - 1)
        )
        self.next.on_click(
            lambda _: setattr(self.slider, 'value', self.slider.value + 1)
        )

        super().__init__(
            [self.slider, self.prev, self.next],
            layout={'border': '1px solid black', 'padding': '0px 10px 0px 10px'},
        )

    @property
    def dim(self) -> str:
        """
        Get the dimension this slider controls.
        """
        return self._dim

    def _on_subwidget_change(self, _=None) -> None:
        self.value = (self.dim, self.slider.value)

    def _update_navigation_status(self, _=None) -> None:
        self.prev.disabled = self.slider.value <= self.slider.min
        self.next.disabled = self.slider.value >= self.slider.max


def _add_missing_coordinates(da: sc.DataArray) -> sc.DataArray:
    """
    Add missing coordinates to a DataArray. The coordinates are created as arange
    arrays based on the size of each dimension.

    Parameters
    ----------
    da:
        The DataArray to process.
    """
    return da.assign_coords(
        {
            dim: sc.arange(dim, sz)
            for dim, sz in da.sizes.items()
            if dim not in da.coords
        }
    )


def _chain_slice(
    data: sc.DataArray | sc.Variable, slices: list[tuple[str, int]]
) -> sc.DataArray | sc.Variable:
    """
    Slice a DataArray or Variable based on the provided slices.

    Parameters
    ----------
    data:
        The data to process.
    slices:
        A list of tuples, each containing a dimension name and an index.
    """
    out = data
    for s in slices:
        if s[0] in out.dims:
            out = out[s]
    return out


def _find_limits(
    fig: FigureLike, scale: Literal["linear", "log"]
) -> tuple[float, float]:
    (a,) = fig.view.artists.values()
    bounds = axis_bounds(keys=('cmin', 'cmax'), x=a.data, scale=scale)
    return bounds["cmin"], bounds["cmax"]


def _get_not_none(args: dict[str, Any], default: Any) -> Any:
    not_none = [k for k, v in args.items() if v is not None]
    if len(not_none) > 1:
        raise ValueError(f"Cannot specify both {not_none[0]} and {not_none[1]}")
    if not_none:
        return args[not_none[0]]
    return default


def _add_segments(x0, y0, x1, y1):
    return np.stack([np.column_stack((x0, y0)), np.column_stack((x1, y1))], axis=1)


def _mask_to_segments(mask: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute boundary segments around masked cells.

    Parameters
    ----------
    mask : (ny, nx) array
        Boolean mask. True indicates masked cells.
    x : (nx + 1,) array
        X bin edges.
    y : (ny + 1,) array
        Y bin edges.

    Returns
    -------
    segments : (n, 2, 2) ndarray
        Line segments suitable for matplotlib LineCollection.
    """

    ny, nx = mask.shape

    if len(x) != nx + 1 or len(y) != ny + 1:
        raise ValueError(
            "x and y must contain one more element than mask columns and rows."
        )

    X, Y = np.meshgrid(x, y)
    segments = []

    # Internal horizontal boundaries
    j, i = np.where(mask[:-1, :] != mask[1:, :])
    segments.append(
        _add_segments(X[j + 1, i], Y[j + 1, i], X[j + 1, i + 1], Y[j + 1, i + 1])
    )

    # Internal vertical boundaries
    j, i = np.where(mask[:, :-1] != mask[:, 1:])
    segments.append(
        _add_segments(X[j, i + 1], Y[j, i + 1], X[j + 1, i + 1], Y[j + 1, i + 1])
    )

    # Outer boundaries: bottom, top, left, right
    for edge_mask, x0, y0, x1, y1 in [
        (mask[0, :], X[0, :-1], Y[0, :-1], X[0, 1:], Y[0, 1:]),
        (mask[-1, :], X[-1, :-1], Y[-1, :-1], X[-1, 1:], Y[-1, 1:]),
        (mask[:, 0], X[:-1, 0], Y[:-1, 0], X[1:, 0], Y[1:, 0]),
        (mask[:, -1], X[:-1, -1], Y[:-1, -1], X[1:, -1], Y[1:, -1]),
    ]:
        i = np.where(edge_mask)[0]
        segments.append(_add_segments(x0[i], y0[i], x1[i], y1[i]))

    segments = [s for s in segments if len(s)]

    return np.concatenate(segments) if segments else np.empty((0, 2, 2))


class MaskEditor(ipw.VBox):
    def __init__(
        self,
        data: sc.DataArray,
        *,
        horizontal: str,
        vertical: str,
        instrument: str,
        detector_name: str,
        figsize: tuple[int, int] = (11, 8),
        norm: Literal["linear", "log"] | None = None,
        logc: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        cmin: float | None = None,
        cmax: float | None = None,
        cmap: str = "viridis",
        selected_mask_color: str = "red",
        **kwargs,
    ):
        """GUI to view detector data and edit masks.

        Parameters
        ----------
        data:
            DataArray containing the detector data.
        horizontal:
            The dimension to place along the horizontal axis.
        vertical:
            The dimension to place along the vertical axis.
        instrument:
            Name of the instrument. This is required to identify the instrument when
            saving the masks to a NeXus file.
        detector_name:
            Name of the detector. This is required to identify the detector when saving
            the masks to a NeXus file.
        figsize:
            Size of the figures in inches (width, height).
        norm:
            Normalization for the colormap. Can be 'linear' or 'log'. Deprecated, prefer
            using ``logc`` instead.
        logc:
            Boolean indicating whether to use a logarithmic color scale.
        vmin:
            Minimum value for the colormap.
        vmax:
            Maximum value for the colormap.
        cmin:
            Minimum value for the color scale.
        cmax:
            Maximum value for the color scale.
        cmap:
            Colormap to use for the image.
        selected_mask_color:
            Color to use for the outline of the selected masks.
        kwargs:
            Additional arguments are forwarded to the plotting function.
        """

        check_interactive_backend()

        self._instrument = instrument
        self._detector_name = detector_name
        self._selected_mask_color = selected_mask_color

        if hasattr(data, 'items'):
            raise ValueError("Expected a single DataArray, got a DataGroup or dict.")

        self._horizontal = horizontal
        self._vertical = vertical
        other_dims = [
            dim for dim in data.dims if dim not in (self._horizontal, self._vertical)
        ]

        self._data = _add_missing_coordinates(
            data.transpose([self._vertical, self._horizontal, *other_dims])
        )

        self._input_node = pp.Node(self._data.drop_masks(self._data.masks))
        self._masks = {
            key: mask.copy(deep=True) for key, mask in self._data.masks.items()
        }

        self.dim_sliders = {
            dim: DimSlider(sizes=self._data.sizes, dim=dim) for dim in other_dims
        }
        self._collect_node = pp.Node(
            lambda *args: args,
            *[pp.widget_node(slider) for slider in self.dim_sliders.values()],
        )
        self._apply_masks_node = pp.Node(
            lambda da, masks: da.assign_masks(masks),
            da=self._input_node,
            masks=self._masks,
        )
        self._slice_node = pp.Node(
            _chain_slice,
            data=self._apply_masks_node,
            slices=self._collect_node,
        )

        log_norm = _get_not_none({"logc": logc, "norm": norm}, False)
        log_norm = {"log": True, "linear": False}.get(log_norm, log_norm)
        _kwargs = {
            **{
                "hide_log_buttons": True,
                "autoscale": False,
                "logc": log_norm,
                "title": self._detector_name,
            },
            **kwargs,
        }

        self.mask_control = MaskControl(
            masks={name: mask.dims for name, mask in self._masks.items()},
            # If the detector_number coordinate exists, use its dims for the masks
            dims=self._data.coords.get("detector_number", self._data).dims,
            on_add_mask=self._add_new_mask,
            on_remove_mask=self._remove_mask,
        )
        self.mask_control.on_save(self._save_masks)

        self.fig = pp.imagefigure(
            self._slice_node, cbar=True, cmap=cmap, figsize=figsize, **_kwargs
        )

        fig_dims = self.fig.view._dims
        self._selected_mask_node = pp.widget_node(self.mask_control)
        self._extract_selected_mask = pp.Node(
            self._update_contours,
            da=self._slice_node,
            mask_name=self._selected_mask_node,
            xdim=fig_dims["x"],
            ydim=fig_dims["y"],
        )
        self._contours = None

        self.fig.fig.canvas.mpl_connect('button_press_event', self._toggle_mask)

        self.color_control = ColorControl(log=log_norm, cmap=cmap)
        self.color_control.on_limit_change(self._update_color_range)
        self.color_control.on_log_toggle(self._toggle_log)
        self.color_control.on_fit_click(self._fit_cmap_range)
        color_min, color_max = _find_limits(
            self.fig, scale="log" if log_norm else "linear"
        )
        self.color_control.vmin = _get_not_none({"vmin": vmin, "cmin": cmin}, color_min)
        self.color_control.vmax = _get_not_none({"vmax": vmax, "cmax": cmax}, color_max)

        list_of_sliders = list(self.dim_sliders.values())
        box_children = [
            list_of_sliders[0] if len(list_of_sliders) > 0 else ipw.Label(value=""),
            list_of_sliders[1] if len(list_of_sliders) > 1 else ipw.Label(value=""),
            self.color_control,
        ]
        if len(list_of_sliders) > 2:
            box_children.extend(list_of_sliders[2:])
        sliders_and_color_box = ipw.GridBox(
            children=box_children,
            layout={
                "width": '87em',
                "grid_template_columns": '32% 32% 32%',
                "grid_template_rows": 'auto ' * (len(box_children) // 3 + 1),
                "grid_gap": '1px 2%',
            },
        )

        super().__init__([self.mask_control, sliders_and_color_box, self.fig])

    def _update_contours(
        self, da: sc.DataArray, mask_name: str | None, xdim: str, ydim: str
    ) -> None:
        """
        Update the contours for the currently selected masks.
        """
        if mask_name not in da.masks:
            if self._contours is not None:
                self._contours.remove()
            self._contours = None
            self.fig.canvas.draw()
            return

        mask = da.masks[mask_name].broadcast(sizes=da.sizes).values
        x = coord_as_bin_edges(da, xdim).values
        y = coord_as_bin_edges(da, ydim).values

        segments = _mask_to_segments(mask, x, y)
        if self._contours is not None:
            self._contours.set_segments(segments)
        else:
            self._contours = LineCollection(
                segments, colors=self._selected_mask_color, linewidths=1.5
            )
            self.fig.ax.add_collection(self._contours)
        self.fig.canvas.draw()

    def _update_colormapper_norm(self) -> None:
        """
        Update the colormapper normalization (logarithmic or linear).
        """
        norm = "log" if self.color_control.log_button.value else "linear"
        self.fig.view.colormapper.norm = norm

    def _toggle_log(self, _: dict) -> None:
        """
        Toggle the colormapper normalization between logarithmic and linear.
        """
        self._set_color_range()
        self._update_colormapper_norm()

    def _update_view(self) -> None:
        """
        Update the view by autoscaling the colormapper and redrawing the figure.
        """
        self.fig.view.colormapper.autoscale()
        self.fig.canvas.draw()

    def _update_color_range(self, _) -> None:
        """
        Update the color range (vmin and vmax) based on the values in the color control
        widgets.
        """
        self._set_color_range()
        self._update_view()

    def _set_color_range(self) -> None:
        """
        Set the color range (vmin and vmax) with sensible limits, taking the
        normalization scale into account.
        """
        bounds = {"cmin": self.color_control.vmin, "cmax": self.color_control.vmax}
        if self.color_control.log_button.value:
            for key, bound in bounds.items():
                if (bound is not None) and (bound <= 0):
                    bounds[key] = None

        for bound, new in bounds.items():
            if new is None:
                getattr(self.fig.view.colormapper, f"_{bound}").pop('user', None)
            else:
                setattr(self.fig.view.colormapper, bound, new)

    def _fit_cmap_range(self, _=None) -> None:
        """
        Fit the color map range (vmin and vmax) to the data.
        """
        vmin, vmax = _find_limits(
            self.fig, scale="log" if self.color_control.log_button.value else "linear"
        )
        current_vmax = self.color_control.vmax
        if current_vmax is None:
            current_vmax = float('inf')
        # If the new vmin is greater than the current vmax, we have to update the max
        # bound first.
        if vmin > current_vmax:
            self.color_control.vmax = vmax
            self.color_control.vmin = vmin
        else:
            self.color_control.vmin = vmin
            self.color_control.vmax = vmax
        self._update_view()

    def _toggle_mask(self, event: MouseEvent) -> None:
        """
        Toggle a mask at the current mouse position based on the selected masking mode.
        """
        # Ignore the event if no masking mode is selected
        if not self.mask_control.selected:
            return
        # Ignore the event if it occurred outside any axes
        if event.inaxes is None:
            return
        # Ignore the event if the pan/zoom tool is active
        if event.inaxes.get_navigate_mode() is not None:
            return
        # Ignore the event if it occurred outside the current tab's axes (e.g. colorbar)
        if event.inaxes is not self.fig.ax:
            return
        # Ignore the event if it is not a left
        if event.button != 1:
            return

        ydim, xdim = self._vertical, self._horizontal

        # Find the closest coordinate index to the x, y event coords
        xcoord = self._data.coords[xdim]
        if self._data.coords.is_edges(xdim):
            xcoord = sc.midpoints(xcoord, dim=xdim)
        ycoord = self._data.coords[ydim]
        if self._data.coords.is_edges(ydim):
            ycoord = sc.midpoints(ycoord, dim=ydim)
        ix = find_bin_index(xcoord, size=self._data.sizes[xdim], pos=event.xdata)
        iy = find_bin_index(ycoord, size=self._data.sizes[ydim], pos=event.ydata)

        mask = self._masks[self.mask_control.selected]
        slices = []
        mask_dims = mask.dims
        if xdim in mask_dims:
            slices.append((xdim, ix))
        if ydim in mask_dims:
            slices.append((ydim, iy))
        slices.extend(
            [sl.value for dim, sl in self.dim_sliders.items() if dim in mask_dims]
        )
        m = _chain_slice(mask, slices)
        m.values[...] = False if m.values.any() else True

        self._apply_masks_node.notify_children(message=None)
        self.mask_control.set_status("outdated")

    def _add_new_mask(self, name: str, dims: Iterable[str]) -> None:
        """
        Add a new empty mask to the dict of masks with the given name and dimensions.
        """
        new_mask = sc.zeros(
            sizes={dim: self._data.sizes[dim] for dim in dims}, dtype=bool
        )
        self._masks[name] = new_mask

    def _remove_mask(self, name: str) -> None:
        """
        Remove the mask with the given name from the dict of masks.
        """
        del self._masks[name]
        self._apply_masks_node.notify_children(message=None)

    def _save_masks(self, _) -> None:
        """
        Save the current masks to an HDF5 file specified by the filename input.
        If no filename is provided, the method will return without saving. This should
        in principle never happen because the save button should be disabled when no
        filename is provided.
        """
        filename = self.mask_control.filename_input.value
        if not filename:
            self.mask_control.set_status("error")
            return

        try:
            write_pixel_masks(
                filename,
                {self._detector_name: self._masks},
                instrument=self._instrument,
            )
        except Exception:
            self.mask_control.set_status("error")
            return
        self.mask_control.set_status("success")

    @property
    def masked_data(self) -> sc.DataArray:
        """
        Get the data array with the current masks applied.
        """
        return self._data.copy(deep=True).assign_masks(self.masks)

    @property
    def masks(self) -> dict[str, sc.DataArray]:
        """
        Get a copy of the current masks.
        """
        return sc.DataGroup(
            {name: mask.copy(deep=True) for name, mask in self._masks.items()}
        )
