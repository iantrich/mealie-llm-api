"""Mealie tools exposed to LLMs as a Home Assistant LLM API.

Home Assistant's Model Context Protocol Server integration serves every
registered LLM API at `/api/mcp/{api_id}`, with OAuth 2.0 + PKCE and remote
access handled by Home Assistant itself, so registering an API is all this
integration has to do to be reachable by an MCP client.

Non-Assist APIs on those per-API endpoints require an admin Home Assistant
user, enforced in mcp_server.

Parameter schemas are converted for MCP clients by `probatio.to_openapi`, so
the `description=` on each field is what the model reads. Every tool maps onto
a `MealieClient` method of the same name, with the arguments passed through.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import probatio
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.util import dt as dt_util

from .const import DOMAIN, TOOL_PREFIX
from .mealie_client import ENTRY_TYPES, MealieAPIError, MealieClient, ValidationError

_LOGGER = logging.getLogger(__name__)

API_PROMPT = (
    "Use these tools to manage the user's Mealie recipes, meal plan, shopping "
    "lists and pantry.\n"
    "Recipes are identified by slug (from search_recipes), shopping lists and "
    "items by id, meal plan entries by number.\n"
    "Weekly planning: find recipes with search_recipes (it takes tag, category "
    "and food names, not ids), then schedule them with create_mealplan, or "
    "bulk_create_mealplans for a whole week. Show the user the plan before "
    "writing it. Use a title instead of a recipe for leftovers or eating out.\n"
    "Shopping: call list_shopping_lists first to get the list id. "
    "add_recipe_to_shopping_list puts a recipe's ingredients on the list; "
    "add_shopping_items adds loose items by name. Before adding a recipe's "
    "ingredients, check list_pantry and tell the user what is already on hand. "
    "Mark things bought with check_shopping_items rather than deleting them. "
    "Items sort by aisle label: pass label (from list_labels) for items Mealie "
    "does not know, or set_food_label to fix a food for good.\n"
    "Pantry: foods marked on hand are the pantry. list_pantry reads them, "
    "set_pantry adds or removes foods by name. Mealie only tracks on hand or "
    "not, with no quantities.\n"
    "To save a recipe from a link, call import_recipe_from_url. To change a "
    "recipe, read it with get_recipe first and confirm the change with the "
    "user; sending ingredients or instructions to update_recipe replaces all "
    "of them.\n"
    "After cooking something, offer to record it with mark_recipe_made."
)

# Annotation presets. The ToolAnnotations defaults describe the least safe
# case -- a destructive write reaching outside Home Assistant -- so anything
# safer has to say so explicitly.
READ_ONLY = llm.ToolAnnotations(
    read_only=True, destructive=False, idempotent=True, open_world=True
)
WRITE_ADDITIVE = llm.ToolAnnotations(
    read_only=False, destructive=False, idempotent=False, open_world=True
)
WRITE_IDEMPOTENT = llm.ToolAnnotations(
    read_only=False, destructive=False, idempotent=True, open_world=True
)
WRITE_DESTRUCTIVE = llm.ToolAnnotations(
    read_only=False, destructive=True, idempotent=True, open_world=True
)


class MealieTool(llm.Tool):
    """Base for Mealie tools: call the client method named by `method`."""

    integration = DOMAIN
    method: str

    def __init__(self, client: MealieClient) -> None:
        """Store the client this tool calls through."""
        self._client = client

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Run the tool, translating client failures into tool errors.

        Returns a ToolResult rather than a bare dict: Home Assistant accepts a
        JSON object today but deprecates it, and it stops working in 2027.11.
        """
        try:
            result = await getattr(self._client, self.method)(**tool_input.tool_args)
        except ValidationError as err:
            raise HomeAssistantError(str(err)) from err
        except MealieAPIError as err:
            raise HomeAssistantError(f"Mealie request failed: {err}") from err
        return llm.ToolResult(data=result)


def R(key: str, description: str) -> probatio.Required:
    """A required field."""
    return probatio.Required(key, description=description)


def O(key: str, description: str) -> probatio.Optional:  # noqa: E743
    """An optional field."""
    return probatio.Optional(key, description=description)


ID = probatio.Coerce(int)
NUM = probatio.Coerce(float)
NULLABLE_STR = probatio.Any(None, str)

PAGE = {
    O("page", "Page number, starting at 1."): ID,
    O("per_page", "Results per page."): ID,
}
DATE_HELP = "Date as YYYY-MM-DD."
SLUG = "Recipe slug, from search_recipes."
ENTRY_TYPE_HELP = f"One of {', '.join(ENTRY_TYPES)}. Default dinner."

_INGREDIENT = {
    O("food", "Food name, e.g. 'onion'. Matched by name or created."): str,
    O("quantity", "Amount, in the unit given. Default 0."): NUM,
    O("unit", "Unit name, e.g. 'g' or 'cup'. Matched by name or created."): str,
    O("note", "Preparation note, e.g. 'finely chopped'. Required when food is omitted."): str,
}
_RECIPE_FIELDS = {
    O("description", "Short summary."): str,
    O("servings", "Servings the amounts make."): NUM,
    O("yield_text", "Yield label, e.g. '12 cookies'."): str,
    O("prep_time", "Prep time as text, e.g. '15 minutes'."): str,
    O("cook_time", "Cooking time as text, e.g. '1 hour'."): str,
    O("total_time", "Total time as text, e.g. '1 hour 15 minutes'."): str,
    O("source_url", "Web address the recipe came from."): str,
    O("tags", "Tag names; matched by name or created."): [str],
    O("categories", "Category names; matched by name or created."): [str],
}
_MEAL = {
    R("date", DATE_HELP): str,
    O("recipe_slug", "Recipe slug, from search_recipes. Needed when title is omitted."): str,
    O("title", "Entry title, for a meal with no recipe. Needed when recipe_slug is omitted."): str,
    O("entry_type", ENTRY_TYPE_HELP): str,
    O("note", "Free-text note."): str,
    O("scale", "Recipe scale factor, e.g. 2 to double. Default 1."): NUM,
}


def _tool(
    name: str,
    title: str,
    description: str,
    parameters: dict | None,
    annotations: llm.ToolAnnotations,
) -> type[MealieTool]:
    """Build one tool class; `name` doubles as the client method."""
    return type(
        "".join(p.title() for p in name.split("_")) + "Tool",
        (MealieTool,),
        {
            "name": f"{TOOL_PREFIX}{name}",
            "title": title,
            "description": description,
            "parameters": probatio.Schema(parameters or {}),
            "annotations": annotations,
            "method": name,
        },
    )


TOOLS: list[type[MealieTool]] = [
    # recipes
    _tool(
        "search_recipes",
        "Search Mealie recipes",
        "Search recipes. Tags, categories and foods are given by name, not id. "
        "Example: foods=['chicken', 'broccoli'], tags=['weeknight']. Lists "
        "everything when no filter is given. Names that match nothing are "
        "reported in unmatched_names and dropped from the filter.",
        {
            O("query", "Text to look for in recipe names and descriptions."): str,
            O("tags", "Tag names; the recipe needs ANY of them unless require_all_tags."): [str],
            O("categories", "Category names; the recipe needs ANY of them."): [str],
            O("foods", "Food names; the recipe needs ANY of them unless require_all_foods."): [str],
            O("require_all_tags", "Require every tag, not just one."): bool,
            O("require_all_foods", "Require every food, not just one."): bool,
            O("order_by", "Field to sort by, e.g. name, rating, created_at, last_made."): str,
            O("order_direction", "asc or desc."): str,
            **PAGE,
        },
        READ_ONLY,
    ),
    _tool(
        "get_recipe",
        "Get a Mealie recipe",
        "Read one recipe with its ingredients and steps.",
        {R("slug", SLUG): str},
        READ_ONLY,
    ),
    _tool(
        "create_recipe",
        "Create a Mealie recipe",
        "Create a recipe. Foods, units, tags and categories are matched by "
        "name (case-insensitive) or created. To save a recipe from a web page "
        "use import_recipe_from_url instead.",
        {
            R("name", "Recipe title."): str,
            O("ingredients", "Ingredients in order."): [_INGREDIENT],
            O("instructions", "Steps in order, one string each."): [str],
            **_RECIPE_FIELDS,
        },
        WRITE_ADDITIVE,
    ),
    _tool(
        "update_recipe",
        "Update a Mealie recipe",
        "Change a recipe; only the fields given change. tags, categories, "
        "ingredients and instructions REPLACE the existing lists, so read the "
        "recipe first and confirm with the user.",
        {
            R("slug", SLUG): str,
            O("name", "New recipe title."): str,
            O("ingredients", "Replaces ALL ingredients."): [_INGREDIENT],
            O("instructions", "Replaces ALL steps, one string each."): [str],
            **_RECIPE_FIELDS,
        },
        WRITE_DESTRUCTIVE,
    ),
    _tool(
        "import_recipe_from_url",
        "Import a recipe from a web page",
        "Import a recipe from a web page using Mealie's own scraper and save "
        "it. Does not check for a recipe already imported from the same page.",
        {
            R("url", "Address of the recipe page."): str,
            O("include_tags", "Also import the page's tags."): bool,
        },
        WRITE_ADDITIVE,
    ),
    _tool(
        "mark_recipe_made",
        "Record that a recipe was cooked",
        "Set a recipe's last-made date, now or on the date given.",
        {
            R("slug", SLUG): str,
            O("date", DATE_HELP + " Default now."): str,
        },
        WRITE_IDEMPOTENT,
    ),
    _tool(
        "list_tags",
        "List Mealie tags",
        "List recipe tags.",
        {O("query", "Name filter."): str, **PAGE},
        READ_ONLY,
    ),
    _tool(
        "list_categories",
        "List Mealie categories",
        "List recipe categories.",
        {O("query", "Name filter."): str, **PAGE},
        READ_ONLY,
    ),
    # foods and units
    _tool(
        "list_foods",
        "List Mealie foods",
        "List foods (ingredients) and whether each is on hand.",
        {O("query", "Name filter."): str, **PAGE},
        READ_ONLY,
    ),
    _tool(
        "list_units",
        "List Mealie units",
        "List measurement units.",
        {O("query", "Name filter."): str, **PAGE},
        READ_ONLY,
    ),
    _tool(
        "list_labels",
        "List Mealie aisle labels",
        "List the aisle labels that foods and shopping items are grouped by.",
        None,
        READ_ONLY,
    ),
    _tool(
        "set_food_label",
        "Put a food in an aisle",
        "Give a food an aisle label, so its shopping items sort there from now "
        "on. The food and label must already exist (list_foods, list_labels).",
        {
            R("food", "Food name, e.g. 'milk'."): str,
            R("label", "Aisle label name, from list_labels."): str,
        },
        WRITE_IDEMPOTENT,
    ),
    _tool(
        "parse_ingredient",
        "Parse an ingredient line",
        "Split a line like '2 cups flour' into quantity, unit and food. "
        "Nothing is saved.",
        {R("text", "One ingredient line, e.g. '2 cups flour'."): str},
        READ_ONLY,
    ),
    # pantry
    _tool(
        "list_pantry",
        "List the pantry",
        "List foods marked as on hand.",
        None,
        READ_ONLY,
    ),
    _tool(
        "set_pantry",
        "Update the pantry",
        "Mark foods as on hand, or no longer on hand. Foods are matched by "
        "name or created.",
        {
            R("foods", "Food names, e.g. ['flour', 'rice']."): [str],
            O("on_hand", "True (default) adds them to the pantry, false removes."): bool,
        },
        WRITE_IDEMPOTENT,
    ),
    # meal plan
    _tool(
        "get_mealplans",
        "List the meal plan",
        "List meal plan entries, oldest first. Give both dates to see a range.",
        {
            O("start_date", DATE_HELP): str,
            O("end_date", DATE_HELP): str,
            **PAGE,
        },
        READ_ONLY,
    ),
    _tool(
        "get_todays_mealplan",
        "Get today's meal plan",
        "List what is planned for today.",
        None,
        READ_ONLY,
    ),
    _tool(
        "create_mealplan",
        "Add a meal plan entry",
        "Plan a recipe, or a free-text title such as 'leftovers', on a date.",
        _MEAL,
        WRITE_ADDITIVE,
    ),
    _tool(
        "bulk_create_mealplans",
        "Add many meal plan entries",
        "Plan several entries in one call, e.g. a week of dinners. One failing "
        "entry does not stop the others; failures are listed with their index.",
        {R("entries", "Entries to create."): [_MEAL]},
        WRITE_ADDITIVE,
    ),
    _tool(
        "update_mealplan",
        "Update a meal plan entry",
        "Change an entry; only the fields given change. Pass recipe_slug as "
        "null to unlink the recipe.",
        {
            R("id", "Entry id, from get_mealplans."): ID,
            O("date", DATE_HELP): str,
            O("recipe_slug", "New recipe slug, or null to unlink."): probatio.Any(None, str),
            O("title", "Entry title."): str,
            O("entry_type", ENTRY_TYPE_HELP): str,
            O("note", "Free-text note."): str,
            O("scale", "Recipe scale factor."): NUM,
        },
        WRITE_IDEMPOTENT,
    ),
    _tool(
        "delete_mealplan",
        "Delete a meal plan entry",
        "Remove an entry from the meal plan.",
        {R("id", "Entry id, from get_mealplans."): ID},
        WRITE_DESTRUCTIVE,
    ),
    # shopping
    _tool(
        "list_shopping_lists",
        "List Mealie shopping lists",
        "List shopping lists; use the id in the other shopping tools.",
        None,
        READ_ONLY,
    ),
    _tool(
        "create_shopping_list",
        "Create a shopping list",
        "Create an empty shopping list.",
        {R("name", "List name."): str},
        WRITE_ADDITIVE,
    ),
    _tool(
        "get_shopping_list",
        "Get a shopping list",
        "Read a shopping list with all its items, checked and unchecked.",
        {R("id", "List id, from list_shopping_lists."): str},
        READ_ONLY,
    ),
    _tool(
        "add_shopping_items",
        "Add items to a shopping list",
        "Add loose items by name. A name that matches a known food is linked "
        "to it, so it lands in the right aisle.",
        {
            R("list_id", "List id, from list_shopping_lists."): str,
            R("items", "Items to add."): [
                {
                    R("name", "Item, e.g. 'milk'."): str,
                    O("quantity", "Amount. Default 1."): NUM,
                    O("unit", "Unit name, e.g. 'bag'."): str,
                    O("label", "Aisle label name, from list_labels. Overrides the food's label."): str,
                }
            ],
        },
        WRITE_ADDITIVE,
    ),
    _tool(
        "update_shopping_item",
        "Edit a shopping list item",
        "Change an item's text or quantity, or tick it off.",
        {
            R("id", "Item id, from get_shopping_list."): str,
            O("note", "New item text."): str,
            O("quantity", "New quantity."): NUM,
            O("checked", "True when bought."): bool,
            O("label", "Aisle label name, from list_labels."): str,
        },
        WRITE_IDEMPOTENT,
    ),
    _tool(
        "check_shopping_items",
        "Tick off shopping items",
        "Mark several items bought (or not bought) at once.",
        {
            R("ids", "Item ids, from get_shopping_list."): [str],
            O("checked", "True (default) marks bought, false un-ticks."): bool,
        },
        WRITE_IDEMPOTENT,
    ),
    _tool(
        "delete_shopping_items",
        "Delete shopping items",
        "Remove items from their lists. To record that something was bought "
        "use check_shopping_items instead.",
        {R("ids", "Item ids, from get_shopping_list."): [str]},
        WRITE_DESTRUCTIVE,
    ),
    _tool(
        "add_recipe_to_shopping_list",
        "Add a recipe to the shopping list",
        "Put a recipe's ingredients on a shopping list, optionally scaled.",
        {
            R("list_id", "List id, from list_shopping_lists."): str,
            R("recipe_slug", SLUG): str,
            O("scale", "Multiplier, e.g. 2 to double. Default 1."): NUM,
        },
        WRITE_ADDITIVE,
    ),
    _tool(
        "remove_recipe_from_shopping_list",
        "Remove a recipe from the shopping list",
        "Take a recipe's ingredients back off a shopping list.",
        {
            R("list_id", "List id, from list_shopping_lists."): str,
            R("recipe_slug", SLUG): str,
            O("scale", "Multiplier to remove. Default 1."): NUM,
        },
        WRITE_DESTRUCTIVE,
    ),
]


# --------------------------------------------------------------------- API


@dataclass(slots=True, kw_only=True)
class MealieLLMAPI(llm.API):
    """The Mealie API, as offered to LLM clients.

    `llm.API` is a slotted dataclass, so `client` must be a declared field --
    assigning it to an instance afterwards raises AttributeError.
    """

    client: MealieClient

    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        """Build the tool set for one request."""
        # Built per request, so the date is always current. A model planning
        # "this week" has no other reliable source for today's date.
        today = dt_util.now()
        return llm.APIInstance(
            api=self,
            api_prompt=f"Today is {today:%A, %Y-%m-%d}.\n{API_PROMPT}",
            llm_context=llm_context,
            tools=_build_tools(self.client),
        )


def _build_tools(client: MealieClient) -> list[llm.Tool]:
    """Return every Mealie tool, bound to the given client."""
    return [tool(client) for tool in TOOLS]


def async_register(
    hass: HomeAssistant, api_id: str, api_name: str, client: MealieClient
) -> Any:
    """Register the Mealie LLM API and return the unregister callback."""
    _LOGGER.debug("Registering Mealie LLM API as %s", api_id)
    return llm.async_register_api(
        hass, MealieLLMAPI(hass=hass, id=api_id, name=api_name, client=client)
    )
