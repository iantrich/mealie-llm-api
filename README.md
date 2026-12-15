# Mealie LLM API — Home Assistant

A Home Assistant custom integration that gives LLM clients, such as Claude,
tools for your [Mealie](https://mealie.io/) server: recipes, meal plan,
shopping lists and the on-hand pantry.

It registers a Home Assistant **LLM API**. Home Assistant's
[Model Context Protocol Server](https://www.home-assistant.io/integrations/mcp_server/)
integration serves it to MCP clients, with sign-in handled by Home Assistant
and remote access through Home Assistant Cloud (Nabu Casa) or your own setup.

Tool definitions and Mealie API behaviour are ported from
[rldiao/mealie-mcp-server](https://github.com/rldiao/mealie-mcp-server),
trimmed to the everyday kitchen workflow. Routes and field names were checked
against Mealie v3.33.

## Setup

1. In Mealie, open your **profile → API Tokens** and create a token.
2. Install through HACS as a custom repository, or copy
   `custom_components/mealie_llm` into your Home Assistant `custom_components`
   folder, then restart.
3. Add the **Mealie LLM API** integration and enter your Mealie address and the
   token.
4. In the Model Context Protocol Server integration, select the **Mealie** API.

Requires Mealie 3.x and Home Assistant 2026.10 or newer.

## What you can do

- **Plan meals:** search recipes by tag, category or food name, schedule them
  (a whole week in one request), add free-text entries like "leftovers".
- **Shop:** put a recipe's ingredients on a list (scaled), add loose items by
  name, tick things off in bulk.
- **Manage recipes:** read, create and edit recipes, or import one from a web
  page with Mealie's own scraper.
- **Remember what you cooked:** record the last-made date.
- **Keep the pantry:** see and change which foods are on hand.

## Tools

All names are prefixed `mealie_llm__`.

| Area | Tools |
|---|---|
| Recipes | `search_recipes`, `get_recipe`, `create_recipe`, `update_recipe` (**destructive**), `import_recipe_from_url`, `mark_recipe_made`, `list_tags`, `list_categories` |
| Foods and units | `list_foods`, `list_units`, `list_labels`, `set_food_label`, `parse_ingredient`, `list_pantry`, `set_pantry` |
| Meal plan | `get_mealplans`, `get_todays_mealplan`, `create_mealplan`, `bulk_create_mealplans`, `update_mealplan`, `delete_mealplan` (**destructive**) |
| Shopping | `list_shopping_lists`, `create_shopping_list`, `get_shopping_list`, `add_shopping_items`, `update_shopping_item`, `check_shopping_items`, `delete_shopping_items` (**destructive**), `add_recipe_to_shopping_list`, `remove_recipe_from_shopping_list` (**destructive**) |

Recipes cannot be deleted through these tools.

`add_shopping_items`, `set_pantry`, `mark_recipe_made` and the name-based
`search_recipes` are conveniences over the reference server: they take names and
slugs, so a model does not need to look up ids first.

## Not ported

Admin, user, group and household management, cookbooks, webhooks, notifications,
recipe images and assets, comments and timeline, bulk recipe actions, exports,
AI import, recipe duplication and deletion, shopping list rename and delete,
label and tag/category/tool editing, and the generic CRUD for foods and units.
They are out of scope for cooking, and every tool costs the model context.

## Known limits

- **The pantry is Mealie's "on hand" flag**: a food is on hand or not, with no
  quantities, locations or expiry dates. It also drives which ingredients Mealie
  unticks when you add a recipe to a shopping list.
- **Labels** are matched by name against your existing aisle labels. An unknown
  name is refused with the list of known ones; labels are never created or
  edited here.
- **Ratings are not exposed.** Mealie keeps ratings per user, outside the recipe.
- `update_recipe` replaces whole lists (ingredients, instructions, tags,
  categories) rather than editing one entry; the model is told to read the
  recipe and confirm first.
- Foods, units, tags and categories named in `create_recipe` and `update_recipe`
  are created if Mealie does not know them. `add_shopping_items` only links
  names Mealie already knows; anything else is added as plain text.
- Some recipe sites block Mealie's scraper; those imports fail cleanly.

## Development

```
pip install homeassistant pytest pytest-asyncio
pytest
```

Live checks against your own server read the token from a gitignored
`.mealie-token` file in the repository root.
