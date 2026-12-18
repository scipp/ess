# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import errno
from collections.abc import Callable

import pytest

from ess.reduce.nexus._locking import open_without_locking_if_needed


def opener(*errors: OSError) -> tuple[list[bool | None], Callable[[bool | None], str]]:
    """Fails with each of ``errors``, then opens. Also returns the flags it got."""
    flags: list[bool | None] = []
    remaining = iter(errors)

    def open_file(locking: bool | None) -> str:
        flags.append(locking)
        if (err := next(remaining, None)) is not None:
            raise err
        return 'opened'

    return flags, open_file


def test_locks_by_default_if_possible() -> None:
    flags, open_file = opener()
    assert open_without_locking_if_needed(open_file) == 'opened'
    assert flags == [None]


@pytest.mark.parametrize(
    'err',
    [
        OSError(errno.EROFS, 'Read-only file system'),
        OSError("unable to open file (file locking flag values don't match)"),
        OSError("(file locking 'ignore disabled locks' flag values don't match)"),
    ],
)
def test_opens_without_locking_if_locking_fails(err: OSError) -> None:
    flags, open_file = opener(err)
    assert open_without_locking_if_needed(open_file) == 'opened'
    assert flags == [None, False]


def test_other_errors_are_raised_without_another_attempt() -> None:
    flags, open_file = opener(FileNotFoundError(errno.ENOENT, 'No such file'))
    with pytest.raises(FileNotFoundError):
        open_without_locking_if_needed(open_file)
    assert flags == [None]


def test_error_without_locking_is_raised() -> None:
    read_only = OSError(errno.EROFS, 'Read-only file system')
    flags, open_file = opener(read_only, PermissionError(errno.EACCES, 'denied'))
    with pytest.raises(PermissionError):
        open_without_locking_if_needed(open_file)
    assert flags == [None, False]
