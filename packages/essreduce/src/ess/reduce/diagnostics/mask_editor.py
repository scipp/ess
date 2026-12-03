# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import math
from collections.abc import Callable, Iterable
from functools import partial
from types import MappingProxyType
from typing import Literal

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import plopp as pp
import scipp as sc
from matplotlib.backend_bases import MouseEvent
from matplotlib.gridspec import GridSpec
from plopp.graphics.bbox import axis_bounds

from ..masking import write_pixel_masks

BUTTON_STYLE = {"width": "3.0em"}
THIN_BUTTON_STYLE = {'width': '1.23em', 'padding': '0px'}


class MaskWidget(ipw.HBox):
    def __init__(self, name: str, dims: Iterable[str], on_delete: Callable):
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
    def __init__(self, dims: Iterable[str]):
        self.name = ipw.Text(value='', layout={'width': '10em'})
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
        super().__init__(
            [self.name, *self.dims.values(), self.add, self.cancel],
            layout={'border': '1px solid black'},
        )

    def reset(self) -> None:
        self.name.value = ''
        for check in self.dims.values():
            check.value = False

    @property
    def selected_dims(self) -> list[str]:
        return [dim for dim, check in self.dims.items() if check.value]


class MaskControl(ipw.HBox):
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

        # self.selector = ipw.Dropdown(
        #     options=["", *masks],
        #     value="",
        #     description='Edit mask:',
        #     layout={'width': '200px'},
        # )
        self.clear_button = ipw.Button(
            icon='trash',
            tooltip='Remove all currently visible masks',
            layout=BUTTON_STYLE,
            disabled=True,
        )
        self.filename_input = ipw.Text(value='', layout={"width": "150px"})
        self.save_button = ipw.Button(
            icon='save', tooltip='Save masks', layout=BUTTON_STYLE, disabled=True
        )
        self.filename_input.observe(
            lambda change: setattr(
                self.save_button, 'disabled', not bool(change['new'])
            ),
            names='value',
        )

        self.add_new_mask_button.on_click(self.open_new_mask)
        self._new_mask_widget = EditableMaskWidget(dims=self.dims)
        self._new_mask_widget.add.on_click(self.add_new_mask)
        self._new_mask_widget.cancel.on_click(self.cancel_new_mask)

        self.label = ipw.HTML(value="Masks: &nbsp;")

        super().__init__(
            [
                self.label,
                *self.masks.values(),
                self.add_new_mask_button,
                # self.clear_button,
                # ipw.HTML(value="&nbsp;&nbsp; Save to file: &nbsp;"),
                # self.filename_input,
                # self.save_button,
            ],
            layout={
                "width": "60em"
                # 'border': '1px solid black',
                # 'padding': '0px 10px 0px 10px',
                # 'flex': '1 1 0%',
                # 'flex_flow': 'row wrap',
                # 'min_width': '0',
            },
        )

    def sync(self, change: dict) -> None:
        if not change["new"]:
            return
        mask_toggled = change["owner"].description
        for name in [key for key in self.masks.keys() if key != mask_toggled]:
            if self.masks[name].button.value:
                self.masks[name].button.value = False

    @property
    def selected(self) -> str:
        for name, widget in self.masks.items():
            if widget.button.value:
                return name
        return None

    # def on_clear(self, callback: callable) -> None:
    #     """
    #     Register a callback to be called when the clear button is clicked.
    #     """
    #     self.clear_button.on_click(callback)

    def on_save(self, callback: callable) -> None:
        """
        Register a callback to be called when the save button is clicked.
        """
        self.save_button.on_click(callback)

    def open_new_mask(self, owner) -> None:
        self._new_mask_widget.reset()
        self.children = [self.label, *self.masks.values(), self._new_mask_widget]

    def add_new_mask(self, owner) -> None:
        name = self._new_mask_widget.name.value
        if not name:
            return
        if not any(check.value for check in self._new_mask_widget.dims.values()):
            return
        if name in self.masks:
            return
        new_mask = MaskWidget(
            name=name,
            dims=self._new_mask_widget.selected_dims,
            on_delete=self.remove_mask,
        )
        new_mask.button.observe(self.sync, names='value')
        self.masks[name] = new_mask
        self.children = [self.label, *self.masks.values(), self.add_new_mask_button]
        self.on_add_mask(name=new_mask.name, dims=new_mask.dims)

    def cancel_new_mask(self, owner) -> None:
        self.children = [self.label, *self.masks.values(), self.add_new_mask_button]

    def remove_mask(self, owner, mask_name) -> None:
        self.masks[mask_name].button.unobserve(self.sync, names='value')
        del self.masks[mask_name]
        self.children = [self.label, *self.masks.values(), self.add_new_mask_button]
        self.on_remove_mask(name=mask_name)


class ColorControl(ipw.HBox):
    def __init__(self, log: bool = False):
        """
        The color control widget allows controlling the color scale limits and toggling
        logarithmic scaling.

        Parameters
        ----------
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

        super().__init__(
            [
                ipw.Label("Colorscale:"),
                self._vmin,
                self._vmax,
                self.log_button,
                self.fit_button,
            ],
            layout={
                'border': '1px solid black',
                'padding': '0px 10px 0px 10px',
            },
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
        try:
            return float(self._vmin.value)
        except ValueError:
            return None

    @vmin.setter
    def vmin(self, value: float) -> None:
        if value is not None:
            self._vmin.value = str(value)

    @property
    def vmax(self) -> float | None:
        try:
            return float(self._vmax.value)
        except ValueError:
            return None

    @vmax.setter
    def vmax(self, value: float) -> None:
        if value is not None:
            self._vmax.value = str(value)


class DimSlider(ipw.HBox, ipw.ValueWidget):
    def __init__(self, sizes: dict[str, int], dim: str):
        """
        The DimSlider widget is used to control at which index to slice a particular
        dimension of a data array. In addition, it provides an option to sum over the
        dimension instead of selecting a specific index.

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
    def dim(self):
        return self._dim

    def _on_subwidget_change(self, _=None):
        self.value = (self.dim, self.slider.value)

    def _update_navigation_status(self, _=None):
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


def _slice_data(da: sc.DataArray, slices: list[tuple[str, int | None]]) -> sc.DataArray:
    """
    Slice a DataArray based on the provided slices and operation.
    If an index is out of bounds for a dimension, a blank DataArray is created to avoid
    indexing errors.

    Parameters
    ----------
    da:
        The DataArray to process.
    slices:
        A list of tuples, each containing a dimension name and an index or ``None``.
    """
    out = da
    for sl in slices:
        dim, ind = sl
        if dim not in out.sizes:
            continue
        if ind >= out.sizes[dim]:
            # Make a blank data array to avoid indexing errors
            out = sc.full_like(out[dim, 0], value=float("nan"), dtype='float64')
        else:
            out = out[dim, ind]
    return out


def _apply_masks(da: sc.DataArray, masks: dict[str, sc.Variable]) -> sc.DataArray:
    return da.assign_masks(masks)


# def _box_of_sliders(sliders: list[DimSlider]) -> ipw.HBox:
#     return ipw.HBox(
#         [
#             widget
#             for dslider in sliders
#             for widget in (dslider, ipw.HTML('<div style="width: 20px;"></div>'))
#         ]
#     )


def _find_closest(a: np.ndarray, x: float) -> int:
    i = np.searchsorted(a, x)
    if i == 0:
        return 0
    if i == len(a):
        return len(a) - 1
    return i - 1 if abs(a[i - 1] - x) <= abs(a[i] - x) else i


def _slice_mask(mask: sc.Variable, slices: list[tuple[str, int]]) -> sc.Variable:
    out = mask
    for s in slices:
        if s[0] in out.dims:
            out = out[s]
    return out


def _find_limits(fig, scale) -> tuple[float, float]:
    (a,) = fig.view.artists.values()
    bounds = axis_bounds(keys=('cmin', 'cmax'), x=a.data, scale=scale)
    return bounds["cmin"], bounds["cmax"]


class MaskEditor(ipw.VBox):
    def __init__(
        self,
        data: sc.DataArray,
        *,
        horizontal: str,
        vertical: str,
        instrument: str,
        title: str = '',
        figsize: tuple[int, int] = (11, 8),
        norm: Literal["linear", "log"] | None = None,
        logc: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        cmin: float | None = None,
        cmax: float | None = None,
        **kwargs,
    ):
        """GUI to view and mask detector banks.

        Parameters
        ----------
        data:
            DataArray containing detector banks.
        horizontal:
            The dimension to place along the horizontal axis.
        vertical:
            The dimension to place along the vertical axis.
        instrument:
            Name of the instrument.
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
        kwargs:
            Additional arguments are forwarded to the plotting function.
        """
        self._instrument = instrument

        if hasattr(data, 'items'):
            raise ValueError("Expected a single DataArray, got a DataGroup or dict.")

        self._horizontal = horizontal
        self._vertical = vertical
        other_dims = [
            dim for dim in data.dims if dim not in (self._horizontal, self._vertical)
        ]

        self.data = _add_missing_coordinates(
            data.transpose([self._vertical, self._horizontal, *other_dims])
        )

        self.input_node = pp.Node(self.data.drop_masks(self.data.masks))
        self.masks = {
            key: mask.copy(deep=True) for key, mask in self.data.masks.items()
        }

        self.dim_sliders = {
            dim: DimSlider(sizes=self.data.sizes, dim=dim) for dim in other_dims
        }
        self.collect_node = pp.Node(
            lambda *args: args,
            *[pp.widget_node(slider) for slider in self.dim_sliders.values()],
        )
        self.apply_masks_node = pp.Node(
            _apply_masks, da=self.input_node, masks=self.masks
        )
        self.slice_node = pp.Node(
            _slice_data,
            da=self.apply_masks_node,
            slices=self.collect_node,
        )

        if None not in (logc, norm):
            raise ValueError("Only one of 'logc' and 'norm' can be specified.")
        log_norm = {
            None: False,
            True: True,
            False: False,
            "log": True,
            "linear": False,
        }[logc or norm]
        _kwargs = {
            **{"hide_log_buttons": True, "autoscale": False, "logc": log_norm},
            **kwargs,
        }
        self.fig = pp.imagefigure(
            self.slice_node,
            title=title,
            cbar=True,
            # Need to make some horizontal space for the toolbar
            # figsize=(0.96 * figsize[0], figsize[1]),
            figsize=figsize,
            **_kwargs,
        )

        # children = , self.fig]

        self.mask_control = MaskControl(
            masks={name: mask.dims for name, mask in self.masks.items()},
            dims=self.data.dims,
            on_add_mask=self.add_new_mask,
            on_remove_mask=self.remove_mask,
        )
        # self.mask_control.on_clear(self.clear_masks)
        self.mask_control.on_save(self.save_masks)
        self.fig.fig.canvas.mpl_connect('button_press_event', self.toggle_mask)

        self.color_control = ColorControl(log=log_norm)
        self.color_control.on_limit_change(self.update_color_range)
        self.color_control.on_log_toggle(self.toggle_log)
        self.color_control.on_fit_click(self.fit_cmap_range)
        color_min, color_max = _find_limits(
            self.fig, scale="log" if log_norm else "linear"
        )
        if (vmin is not None) and (cmin is not None):
            raise ValueError("Cannot specify both 'vmin' and 'cmin'.")
        if (vmax is not None) and (cmax is not None):
            raise ValueError("Cannot specify both 'vmax' and 'cmax'.")
        self.color_control.vmin = vmin or cmin or color_min
        self.color_control.vmax = vmax or cmax or color_max

        # top_controls = [self.mask_control or ipw.Label(value=""), self.color_control]
        fig_box = ipw.VBox([self.fig])

        list_of_sliders = list(self.dim_sliders.values())
        box_children = [
            list_of_sliders[0] if len(list_of_sliders) > 0 else ipw.Label(value=""),
            list_of_sliders[1] if len(list_of_sliders) > 1 else ipw.Label(value=""),
            self.color_control,
        ]
        for i in range(2, len(list_of_sliders)):
            box_children.append(list_of_sliders[i])

        sliders_and_color_box = ipw.GridBox(
            children=box_children,
            layout={
                "width": '87em',
                "grid_template_columns": '32% 32% 32%',
                "grid_template_rows": 'auto ' * (len(box_children) // 3 + 1),
                "grid_gap": '1px 2%',
            },
        )

        super().__init__([self.mask_control, sliders_and_color_box, fig_box])

    def update_colormapper_norm(self) -> None:
        """
        Update the colormapper normalization (logarithmic or linear).
        """
        self.fig.view.colormapper.norm = (
            "log" if self.color_control.log_button.value else "linear"
        )

    def toggle_log(self, _: dict) -> None:
        """
        Toggle the colormapper normalization between logarithmic and linear.
        """
        self.sync_color_range()
        self.update_colormapper_norm()

    def update_view(self):
        self.fig.view.colormapper.autoscale()
        self.fig.canvas.draw()

    def update_color_range(self, _) -> None:
        self.sync_color_range()
        self.update_view()

    def sync_color_range(self) -> None:
        """
        Update the color range (vmin and vmax) for all current figures based on the
        values in the color control widgets.
        """
        bounds = {"cmin": self.color_control.vmin, "cmax": self.color_control.vmax}
        if self.color_control.log_button.value:
            for key, bound in bounds.items():
                if (bound is not None) and (bound <= 0):
                    bounds[key] = None

        # figs = self.current_figs
        # for f in figs:
        for bound, new in bounds.items():
            if new is None:
                getattr(self.fig.view.colormapper, f"_{bound}").pop('user', None)
            else:
                setattr(self.fig.view.colormapper, bound, new)

    def fit_cmap_range(self, _=None) -> None:
        """
        Fit the color map range (vmin and vmax) to the data for all current figures.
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
        self.update_view()

    def toggle_mask(self, event: MouseEvent) -> None:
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
        # Ignore the event if it is not a left or right click
        if event.button not in (1, 3):
            return

        ydim, xdim = self._vertical, self._horizontal

        # Find the closest coordinate index to the x, y event coords
        xcoord = self.data.coords[xdim]
        if self.data.coords.is_edges(xdim):
            xcoord = sc.midpoints(xcoord, dim=xdim)
        ycoord = self.data.coords[ydim]
        if self.data.coords.is_edges(ydim):
            ycoord = sc.midpoints(ycoord, dim=ydim)
        ix = _find_closest(xcoord.values, event.xdata)
        iy = _find_closest(ycoord.values, event.ydata)

        if event.button == 1:
            masks = [self.masks[self.mask_control.selected]]
        else:
            masks = self.masks.values()

        for mask in masks:
            slices = []
            mask_dims = mask.dims
            if xdim in mask_dims:
                slices.append((xdim, ix))
            if ydim in mask_dims:
                slices.append((ydim, iy))
            slices.extend(
                [sl.value for dim, sl in self.dim_sliders.items() if dim in mask_dims]
            )
            m = _slice_mask(mask, slices)
            m.values[...] = {1: True, 3: False}[event.button]

        self.apply_masks_node.notify_children(message=None)

    def add_new_mask(self, name: str, dims: Iterable[str]) -> None:
        print(f"Adding new mask: {name} with dims: {dims}")
        new_mask = sc.zeros(
            sizes={dim: self.data.sizes[dim] for dim in dims}, dtype=bool
        )
        self.masks[name] = new_mask

    def remove_mask(self, name: str) -> None:
        del self.masks[name]
        self.apply_masks_node.notify_children(message=None)

    # def clear_masks(self, _) -> None:
    #     """
    #     Clear all currently visible masks for the current tab/bank.
    #     """
    #     key = self.current_key
    #     slices = [sl.value for sl in self.bank_dim_sliders[key]]

    #     for mask in self.masks[key].values():
    #         m = _slice_mask(mask, slices)
    #         m.values[...] = False

    #     self.apply_masks_nodes[key].notify_children(message=None)

    def save_masks(self, _) -> None:
        """
        Save the current masks to an HDF5 file specified by the filename input.
        If no filename is provided, the method will return without saving. This should
        in principle never happen because the save button should be disabled when no
        filename is provided.
        """

        filename = self.mask_control.filename_input.value
        if not filename:
            return

        # # When we save, compare with original masks and remove any masks that are
        # # all false that were not in the originals. This is needed because for logic
        # # simplicity, we created masks for all detector banks to begin with, but they
        # # shouldn't appear in the output if they were never modified.
        # to_file = {}
        # for key, masks in self.masks.items():
        #     for name, mask in masks.items():
        #         if not mask.values.any() and (
        #             (key not in self.original_masks)
        #             or (name not in self.original_masks[key])
        #         ):
        #             continue
        #         if key not in to_file:
        #             to_file[key] = {}
        #         to_file[key][name] = mask

        write_pixel_masks(filename, self.masks, instrument=self._instrument)
