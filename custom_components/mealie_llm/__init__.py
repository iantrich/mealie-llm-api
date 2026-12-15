"""The Mealie LLM API integration.

Exposes Mealie recipe, meal plan, shopping list and pantry tools to LLM
clients by registering a Home Assistant LLM API. Home Assistant's Model Context
Protocol Server integration then serves them over `/api/mcp`, so this
integration owns no transport, no OAuth and no remote-access configuration.
"""

from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_TOKEN, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from . import llm_api
from .const import LLM_API_ID, LLM_API_NAME
from .mealie_client import MealieAPIError, MealieAuthError, MealieClient

_LOGGER = logging.getLogger(__name__)

type MealieConfigEntry = ConfigEntry[MealieClient]


async def async_setup_entry(hass: HomeAssistant, entry: MealieConfigEntry) -> bool:
    """Check the token works, then register the LLM API."""
    client = MealieClient(
        async_get_clientsession(hass), entry.data[CONF_URL], entry.data[CONF_TOKEN]
    )
    try:
        await client.validate()
    except MealieAuthError as err:
        raise ConfigEntryAuthFailed(f"Mealie rejected the token: {err}") from err
    except MealieAPIError as err:
        raise ConfigEntryNotReady(f"Could not reach Mealie: {err}") from err

    entry.runtime_data = client
    entry.async_on_unload(llm_api.async_register(hass, LLM_API_ID, LLM_API_NAME, client))
    _LOGGER.info("Mealie LLM API registered as %s", LLM_API_ID)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: MealieConfigEntry) -> bool:
    """Deregistration happens through async_on_unload; the session is HA's."""
    return True
