"""The tool layer, exercised against real Home Assistant code.

Schemas are rendered through mcp_server's own _format_tool -- the exact
function that builds what an MCP client receives -- so a schema that probatio
cannot convert, or a missing field description, fails here rather than in
front of the model.
"""
import inspect
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.mcp_server.server import _format_tool
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

sys.path.insert(0, str(Path(__file__).parents[1]))
from custom_components.mealie_llm import llm_api  # noqa: E402
from custom_components.mealie_llm.mealie_client import (  # noqa: E402
    MealieAPIError,
    MealieClient,
    ValidationError,
)

EXPECTED = {
    "search_recipes", "get_recipe", "create_recipe", "update_recipe",
    "import_recipe_from_url", "mark_recipe_made", "list_tags", "list_categories",
    "list_foods", "list_units", "list_labels", "set_food_label", "parse_ingredient", "list_pantry", "set_pantry",
    "get_mealplans", "get_todays_mealplan", "create_mealplan",
    "bulk_create_mealplans", "update_mealplan", "delete_mealplan",
    "list_shopping_lists", "create_shopping_list", "get_shopping_list",
    "add_shopping_items", "update_shopping_item", "check_shopping_items",
    "delete_shopping_items", "add_recipe_to_shopping_list",
    "remove_recipe_from_shopping_list",
}


@pytest.fixture
def client():
    return MagicMock(spec_set=MealieClient)


def tools(client):
    return {t.name.removeprefix("mealie_llm__"): t for t in llm_api._build_tools(client)}


def _call(tool, **args):
    """Call a tool the way Home Assistant does: arguments go through the tool's
    schema first, so defaults and coercions apply before the tool runs."""
    validated = tool.parameters(args)
    return tool.async_call(None, llm.ToolInput(tool_name=tool.name, tool_args=validated), None)


def test_tool_set(client):
    built = llm_api._build_tools(client)
    names = [t.name for t in built]
    assert len(names) == len(set(names))
    assert set(tools(client)) == EXPECTED
    for t in built:
        assert t.name.startswith("mealie_llm__"), t.name
        assert t.integration == "mealie_llm"
        assert t.description and t.title


def test_every_schema_converts_and_documents_every_field(client):
    """Rendered exactly as mcp_server renders it for the client."""
    def walk(name, properties, path):
        for key, prop in properties.items():
            assert prop.get("description") or path, f"{name}: {path}{key} has no description"
            nested = prop.get("items", {}).get("properties")
            if nested:
                walk(name, nested, f"{path}{key}[].")

    for name, tool in tools(client).items():
        spec = _format_tool(tool, None)
        for key, prop in spec.input_schema["properties"].items():
            assert prop.get("description"), f"{name}: {key} has no description"
        walk(name, spec.input_schema["properties"], "")


def test_every_tool_argument_is_accepted_by_its_client_method(client):
    """A schema field the client method cannot take would fail only at call time."""
    for name, tool in tools(client).items():
        sig = inspect.signature(getattr(MealieClient, name))
        takes_any = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        spec = _format_tool(tool, None)
        for key in spec.input_schema["properties"]:
            assert takes_any or key in sig.parameters, f"{name}: {key}"


@pytest.mark.asyncio
async def test_arguments_are_coerced_and_passed_through(client):
    client.get_mealplans = AsyncMock(return_value={"results": []})
    await _call(tools(client)["get_mealplans"], page="2")
    client.get_mealplans.assert_awaited_once_with(page=2)


@pytest.mark.asyncio
async def test_null_is_accepted_where_documented(client):
    client.update_mealplan = AsyncMock(return_value={})
    await _call(tools(client)["update_mealplan"], id=1, recipe_slug=None)
    client.update_mealplan.assert_awaited_once_with(id=1, recipe_slug=None)


@pytest.mark.asyncio
async def test_validation_and_api_errors_become_tool_errors(client):
    client.get_recipe = AsyncMock(side_effect=ValidationError("nope"))
    with pytest.raises(HomeAssistantError, match="nope"):
        await _call(tools(client)["get_recipe"], slug="x")
    client.get_recipe = AsyncMock(side_effect=MealieAPIError(404, "Mealie returned 404"))
    with pytest.raises(HomeAssistantError, match="404"):
        await _call(tools(client)["get_recipe"], slug="x")


@pytest.mark.asyncio
async def test_missing_required_field_is_rejected(client):
    with pytest.raises(Exception):
        await _call(tools(client)["create_mealplan"], title="x")
