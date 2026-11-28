"""The batch clients take every HTTP timeout phase of the settings."""

from __future__ import annotations

import dataclasses

import pytest

from chronotranscriber import ext
from chronotranscriber.batch.clients import BatchClients
from chronotranscriber.common.batch import sdk_http_client
from chronotranscriber.settings import Settings


@pytest.mark.parametrize(
    ("provider", "variable"),
    [("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")],
)
def test_a_batch_client_sends_with_the_write_timeout_of_the_settings(
    monkeypatch: pytest.MonkeyPatch, provider: str, variable: str
) -> None:
    monkeypatch.setenv(variable, "test-key")
    settings = Settings()
    settings = dataclasses.replace(
        settings,
        timeouts=dataclasses.replace(settings.timeouts, write=300.0, pool=45.0),
    )
    clients = BatchClients(settings, "transcription")
    identity = ext.Identity(
        provider=provider, api_key_env=variable, role="transcription"
    )
    client = clients._client(identity)
    timeout = client.timeout
    assert (timeout.read, timeout.connect, timeout.write, timeout.pool) == (
        settings.timeouts.request,
        settings.timeouts.connect,
        300.0,
        45.0,
    )
    # The copy keeps the httpx client and so the capture hooks.
    http = sdk_http_client(client)
    assert http is not None and http.event_hooks["response"]
