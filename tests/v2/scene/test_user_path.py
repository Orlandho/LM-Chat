# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Paths that start with ``~``: with a home folder, and with none, as in a container."""

from __future__ import annotations

from pathlib import Path

import pytest

from orlandodorival.lm_chat.domain import ConfigError, SceneError, SceneUnavailableError
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
from orlandodorival.lm_chat.scene.user_path import expand_user

from ..cli.helpers import copy_example


def test_a_tilde_is_the_home_folder() -> None:
    assert expand_user("~/a.usda", ConfigError) == Path.home() / "a.usda"
    assert expand_user("a~b/~c.usda", ConfigError) == Path("a~b/~c.usda")


@pytest.mark.usefixtures("no_home")
def test_with_no_home_only_a_path_with_a_tilde_is_an_error() -> None:
    assert expand_user("scenes/a.usda", ConfigError) == Path("scenes/a.usda")
    with pytest.raises(ConfigError) as caught:
        expand_user("~/a.usda", ConfigError)
    assert str(caught.value) == "no home folder is known for '~' in '~/a.usda'; write the full path"


@pytest.mark.usefixtures("no_home")
def test_a_stage_opens_and_is_exported_with_no_home(tmp_path: Path) -> None:
    stage = UsdFileStage.open(copy_example(tmp_path))
    assert stage.export(tmp_path / "out.usda").is_file()
    with pytest.raises(SceneError, match="no home folder is known"):
        stage.export("~/out.usda")
    with pytest.raises(SceneUnavailableError, match="no home folder is known"):
        UsdFileStage.open("~/scene.usda")
