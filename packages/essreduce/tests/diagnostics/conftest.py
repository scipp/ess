# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)


import matplotlib.pyplot as plt
import pytest


@pytest.fixture
def widget_backend():
    previous_backend = plt.get_backend()
    plt.switch_backend("module://ipympl.backend_nbagg")
    try:
        yield
    finally:
        plt.close("all")
        plt.switch_backend(previous_backend)
