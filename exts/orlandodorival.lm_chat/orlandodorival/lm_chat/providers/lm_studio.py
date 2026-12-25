# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""LM Studio's own API: which models it has in its memory, and to take one out (LMCHAT-135).

It is next to the OpenAI-compatible one that the chat uses, at the same server and with the same key.
Read on 2026-12-25:

- ``GET /api/v1/models`` lists the models, each with its ``loaded_instances``:
  https://lmstudio.ai/docs/developer/rest/list
- ``POST /api/v1/models/unload`` takes one instance out, by its ``instance_id``, and answers with that id:
  https://lmstudio.ai/docs/developer/rest/unload
- Both are there from LM Studio 0.4.0: https://lmstudio.ai/docs/developer/api-changelog. For an endpoint that
  it does not have, LM Studio answers with status 200 and an ``error``:
  https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/618

``OWNER`` is how the OpenAI-compatible list of models tells that a server is LM Studio, so nobody else has to
be asked for this API. It is not documented, and it is in the answers that people quote from 2025 on
(https://github.com/lmstudio-ai/lms/issues/416 and
https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2051). If a version changes it, nothing breaks:
LM Chat then only offers this for the usual address of LM Studio.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..domain.values import JsonObject
from ._http import HttpClient, HttpFailure, as_dict, as_int, as_list, protocol_failure, to_provider_error
from .base import ProviderConfig, redact_url

MODELS = "../api/v1/models"
"""Next to the "/v1" of the base URL (``HttpClient.url``)."""
OWNER = "organization_owner"
"""``owned_by`` of every model in ``GET /v1/models``. OpenAI's documentation has it with another sign."""

_UNLOAD = f"{MODELS}/unload"


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A model in the memory.

    ``id`` is its name in the API, as in the list of models. A model that is there twice has two of them.
    """

    id: str
    context_length: int | None = None


class LmStudio:
    """The server of ``config``, which gets the key of ``config`` and no other."""

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._http = HttpClient(config, headers)

    def __repr__(self) -> str:
        return f"LmStudio(base_url={redact_url(self._config.base_url)!r})"

    async def loaded_models(self) -> tuple[LoadedModel, ...]:
        """The models that are in the memory now.

        Raises:
            ProviderError: the server did not say it.
        """
        try:
            models = (await self._http.get_json(MODELS)).get("models")
            if not isinstance(models, list):
                raise protocol_failure("the answer has no list of models")
        except HttpFailure as failure:
            raise to_provider_error(failure) from None
        found = {model.id: model for raw in models for model in _loaded(as_dict(raw))}
        return tuple(found.values())

    async def unload(self, instance_id: str) -> None:
        """Take the instance with that id out of the memory.

        Raises:
            ProviderError: the server did not say that it did.
        """
        try:
            answer = await self._http.post_json(_UNLOAD, {"instance_id": instance_id})
            if answer.get("instance_id") != instance_id:
                raise protocol_failure("the answer does not name the model")
        except HttpFailure as failure:
            raise to_provider_error(failure) from None

    async def aclose(self) -> None:
        """Close the connection. Idempotent."""
        await self._http.aclose()


def _loaded(entry: JsonObject) -> list[LoadedModel]:
    """What the list has in memory of one model."""
    found: list[LoadedModel] = []
    for instance in (as_dict(raw) for raw in as_list(entry.get("loaded_instances"))):
        instance_id = instance.get("id")
        if isinstance(instance_id, str) and instance_id:
            length = as_int(as_dict(instance.get("config")).get("context_length"))
            found.append(LoadedModel(instance_id, length))
    return found
