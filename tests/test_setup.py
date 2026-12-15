"""Setup and config flow wiring, with Mealie and Home Assistant stubbed."""
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

sys.path.insert(0, str(Path(__file__).parents[1]))
import custom_components.mealie_llm as integration  # noqa: E402
from custom_components.mealie_llm import config_flow  # noqa: E402
from custom_components.mealie_llm.mealie_client import (  # noqa: E402
    MealieAPIError,
    MealieAuthError,
)


@pytest.fixture
def entry():
    e = MagicMock()
    e.data = {"url": "http://m.local:9000", "token": "tok"}
    return e


async def run_setup(entry, validate):
    """Run setup under the patches; returns (result_or_exception, client, register_mock)."""
    client = MagicMock(validate=validate)
    with patch.object(integration, "MealieClient", return_value=client), \
         patch.object(integration, "async_get_clientsession"), \
         patch.object(integration.llm_api, "async_register", return_value=lambda: None) as reg:
        try:
            result = await integration.async_setup_entry(MagicMock(), entry)
        except Exception as err:  # noqa: BLE001
            result = err
    return result, client, reg


@pytest.mark.asyncio
async def test_setup_registers_the_api(entry):
    result, client, reg = await run_setup(entry, AsyncMock())
    assert result is True
    assert entry.runtime_data is client
    assert reg.call_args.args[1:3] == ("mealie_llm", "Mealie")


@pytest.mark.asyncio
async def test_rejected_token_asks_for_reauth(entry):
    result, _, reg = await run_setup(entry, AsyncMock(side_effect=MealieAuthError(401, "no")))
    assert isinstance(result, ConfigEntryAuthFailed)
    reg.assert_not_called()


@pytest.mark.asyncio
async def test_unreachable_server_is_retried_later(entry):
    result, _, _ = await run_setup(entry, AsyncMock(side_effect=MealieAPIError(0, "down")))
    assert isinstance(result, ConfigEntryNotReady)


async def flow_step(validate, url="http://m.local:9000/settings", configured=False):
    flow = config_flow.MealieConfigFlow()
    flow.hass = MagicMock()
    flow.async_set_unique_id = AsyncMock()
    flow._abort_if_unique_id_configured = MagicMock()
    flow.async_show_form = MagicMock(side_effect=lambda **kw: ("form", kw))
    flow.async_create_entry = MagicMock(side_effect=lambda **kw: ("entry", kw))
    with patch.object(config_flow, "async_get_clientsession"), \
         patch.object(config_flow, "MealieClient", return_value=MagicMock(validate=validate)):
        return await flow.async_step_user({"url": url, "token": "tok"}), flow


@pytest.mark.asyncio
async def test_flow_stores_the_cleaned_url_and_token():
    (kind, kw), flow = await flow_step(AsyncMock())
    assert kind == "entry"
    assert kw["data"] == {"url": "http://m.local:9000", "token": "tok"}
    flow.async_set_unique_id.assert_awaited_once_with("http://m.local:9000")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code"),
    [(MealieAuthError(403, "x"), "invalid_auth"), (MealieAPIError(0, "x"), "cannot_connect")],
)
async def test_flow_reports_bad_token_and_unreachable_server(error, code):
    (kind, kw), _ = await flow_step(AsyncMock(side_effect=error))
    assert kind == "form" and kw["errors"] == {"base": code}


@pytest.mark.asyncio
async def test_flow_rejects_a_nonsense_address():
    (kind, kw), _ = await flow_step(AsyncMock(), url="http://")
    assert kw["errors"] == {"base": "invalid_url"}
