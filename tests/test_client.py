"""Client behaviour: the Mealie quirks, with the HTTP layer replaced."""
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parents[1]))
from custom_components.mealie_llm.mealie_client import (  # noqa: E402
    MealieAPIError,
    MealieAuthError,
    MealieClient,
    ValidationError,
    normalize_url,
)

RECIPE = {"id": "rid-1", "slug": "soup", "name": "Soup", "tags": [{"name": "easy"}]}
ENTRY = {
    "id": 4, "groupId": "g", "userId": "u", "date": "2026-12-15", "entryType": "dinner",
    "title": "", "text": "", "recipeId": "rid-1", "recipeScale": 1.0, "recipe": RECIPE,
}


@pytest.fixture
def client():
    c = MealieClient(None, "mealie.local:9000/some/page?x=1", "SECRET")
    c.request = AsyncMock()
    return c


def calls(client):
    return [(c.args[0], c.args[1]) for c in client.request.await_args_list]


def body_of(client, method, path):
    return next(
        c.kwargs["body"] for c in client.request.await_args_list if c.args[:2] == (method, path)
    )


def test_url_is_reduced_to_its_origin():
    assert normalize_url("http://192.168.68.94:9100/g/home") == "http://192.168.68.94:9100"
    assert normalize_url("192.168.68.94:9100") == "http://192.168.68.94:9100"
    with pytest.raises(ValueError):
        normalize_url("http://")


@pytest.mark.asyncio
async def test_meal_plan_from_recipe_slug_sends_the_recipe_id(client):
    async def api(method, path, **kw):
        return RECIPE if path == "/api/recipes/soup" else ENTRY

    client.request.side_effect = api
    out = await client.create_mealplan(date="2026-12-15", recipe_slug="soup")
    body = body_of(client, "POST", "/api/households/mealplans")
    assert body == {"date": "2026-12-15", "entryType": "dinner", "recipeId": "rid-1"}
    assert out["recipe"] == "Soup" and out["recipe_slug"] == "soup"


@pytest.mark.asyncio
async def test_meal_plan_needs_a_recipe_or_a_title_and_a_known_type(client):
    with pytest.raises(ValidationError):
        await client.create_mealplan(date="2026-12-15")
    with pytest.raises(ValidationError, match="entry_type"):
        await client.create_mealplan(date="2026-12-15", title="x", entry_type="brunch")
    client.request.assert_not_called()


@pytest.mark.asyncio
async def test_bulk_create_reports_failures_and_keeps_going(client):
    async def api(method, path, **kw):
        if path == "/api/recipes/soup":
            return RECIPE
        if kw["body"]["date"] == "2026-12-17":
            raise MealieAPIError(400, "boom")
        return ENTRY

    client.request.side_effect = api
    out = await client.bulk_create_mealplans(
        [
            {"date": "2026-12-15", "recipe_slug": "soup"},
            {"date": "2026-12-16", "title": "Leftovers"},
            {"date": "2026-12-17", "title": "Out"},
            {"date": "2026-12-18"},
        ]
    )
    assert len(out["created"]) == 2
    assert [f["index"] for f in out["failed"]] == [2, 3]


@pytest.mark.asyncio
async def test_update_meal_plan_resends_the_identity_fields_and_can_unlink(client):
    async def api(method, path, **kw):
        return ENTRY

    client.request.side_effect = api
    await client.update_mealplan(4, title="Fish", recipe_slug=None)
    body = body_of(client, "PUT", "/api/households/mealplans/4")
    assert body["groupId"] == "g" and body["userId"] == "u" and body["id"] == 4
    assert body["title"] == "Fish" and body["recipeId"] is None
    with pytest.raises(ValidationError):
        await client.update_mealplan(4)


@pytest.mark.asyncio
async def test_create_recipe_creates_bare_then_patches_with_names_resolved(client):
    created = {"n": 0}

    async def api(method, path, **kw):
        if (method, path) == ("POST", "/api/recipes"):
            return "soup"
        if method == "GET" and path == "/api/foods":
            return {"items": [{"id": "f1", "name": "Onion"}]}
        if method == "GET":
            return {"items": []}
        if method == "POST":
            created["n"] += 1
            return {"id": f"new{created['n']}", "name": kw["body"]["name"]}
        return RECIPE

    client.request.side_effect = api
    await client.create_recipe(
        "Soup",
        ingredients=[{"food": "onion", "quantity": 2, "unit": "cup"}, {"note": "salt"}],
        instructions=["Chop", "Boil"],
        tags=["Easy"],
        servings=4,
    )
    assert body_of(client, "POST", "/api/recipes") == {"name": "Soup"}
    patch = body_of(client, "PATCH", "/api/recipes/soup")
    assert patch["recipeIngredient"][0]["food"] == {"id": "f1", "name": "Onion"}
    assert patch["recipeIngredient"][0]["unit"]["name"] == "cup"
    assert patch["recipeIngredient"][1]["food"] is None
    assert [s["text"] for s in patch["recipeInstructions"]] == ["Chop", "Boil"]
    assert patch["tags"][0]["name"] == "Easy" and patch["recipeServings"] == 4
    assert None not in patch.values()
    # Only one food POST: "onion" matched the existing one.
    assert ("POST", "/api/foods") not in calls(client)


@pytest.mark.asyncio
async def test_create_recipe_with_only_a_name_does_not_patch(client):
    async def api(method, path, **kw):
        return "soup" if method == "POST" else RECIPE

    client.request.side_effect = api
    await client.create_recipe("Soup")
    assert [m for m, _ in calls(client)] == ["POST", "GET"]


@pytest.mark.asyncio
async def test_ingredient_needs_a_food_or_a_note(client):
    client.request.return_value = "soup"
    with pytest.raises(ValidationError):
        await client.update_recipe("soup", ingredients=[{"quantity": 1}])
    with pytest.raises(ValidationError):
        await client.update_recipe("soup")


@pytest.mark.asyncio
async def test_search_resolves_names_and_reports_unmatched(client):
    async def api(method, path, **kw):
        if path == "/api/organizers/tags":
            return {"items": [{"id": "t1", "name": "Weeknight"}]}
        if path == "/api/foods":
            return {"items": []}
        return {"total": 1, "next": None, "items": [RECIPE]}

    client.request.side_effect = api
    out = await client.search_recipes(tags=["weeknight"], foods=["unobtainium"], query="soup")
    params = client.request.await_args_list[-1].kwargs["params"]
    assert ("tags", "t1") in params and ("search", "soup") in params
    assert not [p for p in params if p[0] == "foods"]
    assert out["unmatched_names"] == {"foods": ["unobtainium"]}
    assert out["results"][0]["slug"] == "soup" and out["has_more"] is False


@pytest.mark.asyncio
async def test_add_shopping_items_links_known_foods_and_units(client):
    async def api(method, path, **kw):
        if path == "/api/foods":
            hit = kw["params"][0][1] == "milk"
            return {"items": [{"id": "f1", "name": "Milk"}] if hit else []}
        if path == "/api/units":
            return {"items": [{"id": "u1", "name": "bag"}] if kw["params"][0][1] == "bag" else []}
        return {"createdItems": [{"id": "i1", "note": "x", "checked": False}]}

    client.request.side_effect = api
    await client.add_shopping_items(
        "L1",
        [
            {"name": "milk", "quantity": 2, "unit": "bag"},
            {"name": "string cheese", "unit": "pack"},
        ],
    )
    rows = body_of(client, "POST", "/api/households/shopping/items/create-bulk")
    assert rows[0] == {"shoppingListId": "L1", "quantity": 2, "note": "", "foodId": "f1", "unitId": "u1"}
    assert rows[1]["note"] == "pack string cheese" and "foodId" not in rows[1]


@pytest.mark.asyncio
async def test_check_items_reads_each_then_sends_one_bulk_put(client):
    async def api(method, path, **kw):
        if method == "GET":
            return {"id": path[-2:], "shoppingListId": "L1", "quantity": 1.0, "note": "n",
                    "checked": False, "foodId": None, "unitId": None, "labelId": None,
                    "display": "x"}
        return {"updatedItems": [{"id": "a1", "checked": True}, {"id": "b2", "checked": True}]}

    client.request.side_effect = api
    out = await client.check_shopping_items(["a1", "b2"])
    body = body_of(client, "PUT", "/api/households/shopping/items")
    assert [r["id"] for r in body] == ["a1", "b2"] and all(r["checked"] for r in body)
    assert len(out["updated"]) == 2
    with pytest.raises(ValidationError):
        await client.check_shopping_items(["a1"], checked=None)


@pytest.mark.asyncio
async def test_recipe_to_shopping_list_looks_up_the_id_and_scales(client):
    async def api(method, path, **kw):
        return RECIPE if method == "GET" else {"id": "L1", "name": "x", "listItems": []}

    client.request.side_effect = api
    await client.add_recipe_to_shopping_list("L1", "soup", scale=2)
    assert body_of(client, "POST", "/api/households/shopping/lists/L1/recipe/rid-1") == {
        "recipeIncrementQuantity": 2
    }
    await client.remove_recipe_from_shopping_list("L1", "soup")
    assert body_of(client, "POST", "/api/households/shopping/lists/L1/recipe/rid-1/delete") == {
        "recipeDecrementQuantity": 1
    }


@pytest.mark.asyncio
async def test_pantry_lists_only_foods_on_hand_for_this_household(client):
    async def api(method, path, **kw):
        if path == "/api/households/self":
            return {"slug": "fam"}
        return {"next": None, "items": [
            {"id": "f1", "name": "Rice", "householdsWithIngredientFood": ["other", "fam"]},
            {"id": "f2", "name": "Salt", "householdsWithIngredientFood": ["other"]},
        ]}

    client.request.side_effect = api
    out = await client.list_pantry()
    assert [f["name"] for f in out["results"]] == ["Rice"] and out["count"] == 1


@pytest.mark.asyncio
async def test_pantry_writes_the_household_slug_and_keeps_other_households(client):
    puts = []

    async def api(method, path, **kw):
        if path == "/api/households/self":
            return {"slug": "fam"}
        if method == "GET":
            return {"items": [{"id": "f1", "name": "Rice", "householdsWithIngredientFood": ["other"]}]}
        puts.append(kw["body"])
        return {**kw["body"], "label": None}

    client.request.side_effect = api
    out = await client.set_pantry(["rice"])
    assert puts[0]["householdsWithIngredientFood"] == ["other", "fam"]
    assert out["foods"][0]["on_hand"] is True
    await client.set_pantry(["rice"], on_hand=False)
    assert puts[1]["householdsWithIngredientFood"] == ["other"]


LABELS = {"items": [{"id": "L-dairy", "name": "Dairy"}, {"id": "L-other", "name": "Other"}]}


@pytest.mark.asyncio
async def test_shopping_item_label_is_resolved_by_name_and_unknown_is_refused(client):
    async def api(method, path, **kw):
        if path == "/api/groups/labels":
            return LABELS
        if path == "/api/households/shopping/items/create-bulk":
            return {"createdItems": []}
        return {"items": []}

    client.request.side_effect = api
    await client.add_shopping_items("L1", [{"name": "yogurt", "label": "dairy"}])
    rows = body_of(client, "POST", "/api/households/shopping/items/create-bulk")
    assert rows[0]["labelId"] == "L-dairy"
    client.request.reset_mock()
    with pytest.raises(ValidationError, match="Known labels: Dairy, Other"):
        await client.add_shopping_items("L1", [{"name": "x", "label": "Frozen"}])
    assert ("POST", "/api/households/shopping/items/create-bulk") not in calls(client)


@pytest.mark.asyncio
async def test_update_item_can_change_only_the_label(client):
    async def api(method, path, **kw):
        if path == "/api/groups/labels":
            return LABELS
        if method == "GET":
            return {"id": "i1", "shoppingListId": "L1", "quantity": 1.0, "note": "n", "checked": False}
        return {"updatedItems": [{"id": "i1", "label": {"name": "Dairy"}}]}

    client.request.side_effect = api
    out = await client.update_shopping_item("i1", label="Dairy")
    assert body_of(client, "PUT", "/api/households/shopping/items")[0]["labelId"] == "L-dairy"
    assert out["aisle"] == "Dairy"


@pytest.mark.asyncio
async def test_set_food_label_keeps_the_pantry_flag(client):
    food = {"id": "f1", "name": "Milk", "householdsWithIngredientFood": ["fam"], "labelId": "L-other"}

    async def api(method, path, **kw):
        if path == "/api/groups/labels":
            return LABELS
        if method == "GET":
            return {"items": [food]}
        return {**kw["body"], "label": {"name": "Dairy"}}

    client.request.side_effect = api
    out = await client.set_food_label("milk", "Dairy")
    body = body_of(client, "PUT", "/api/foods/f1")
    assert body["labelId"] == "L-dairy" and body["householdsWithIngredientFood"] == ["fam"]
    assert out["aisle"] == "Dairy"
    client.request.side_effect = _empty
    with pytest.raises(ValidationError, match="No food"):
        await client.set_food_label("nothing", "Dairy")


async def _empty(*args, **kwargs):
    return {"items": []}


@pytest.mark.asyncio
async def test_import_refuses_a_non_slug_answer(client):
    client.request.return_value = None
    with pytest.raises(ValidationError):
        await client.import_recipe_from_url("https://example.com/r")


@pytest.mark.asyncio
async def test_mark_made_sends_a_timestamp(client):
    client.request.return_value = {"name": "Soup", "lastMade": "2026-12-14T12:00:00Z"}
    out = await client.mark_recipe_made("soup", date="2026-12-14")
    assert out["last_made"] == "2026-12-14T12:00:00Z"
    assert body_of(client, "PATCH", "/api/recipes/soup/last-made") == {
        "timestamp": "2026-12-14T12:00:00"
    }


# --- the HTTP layer itself, against a real local server --------------------


class Script:
    """A tiny Mealie stand-in that answers from a queue and records requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    async def handle(self, request):
        self.seen.append((request.method, request.path, request.headers.get("Authorization")))
        status, body, headers = self.replies.pop(0)
        return web.Response(status=status, text=body, headers=headers or {})


@pytest_asyncio.fixture
async def serve():
    servers, sessions = [], []

    async def make(*replies):
        script = Script(*replies)
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", script.handle)
        server = TestServer(app)
        await server.start_server()
        session = aiohttp.ClientSession()
        servers.append(server)
        sessions.append(session)
        return MealieClient(session, str(server.make_url("/")), "SECRET"), script

    yield make
    for s in sessions:
        await s.close()
    for s in servers:
        await s.close()


@pytest.mark.asyncio
async def test_bearer_token_is_sent(serve):
    client, script = await serve((200, '{"ok": 1}', None))
    assert await client.request("GET", "/api/x") == {"ok": 1}
    assert script.seen == [("GET", "/api/x", "Bearer SECRET")]


@pytest.mark.asyncio
async def test_transient_statuses_are_retried_for_gets(serve, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    client, script = await serve(
        (503, "", None), (429, "", {"Retry-After": "1"}), (200, '{"ok": 1}', None)
    )
    assert await client.request("GET", "/api/x") == {"ok": 1}
    assert len(script.seen) == 3


@pytest.mark.asyncio
async def test_a_failed_post_is_not_replayed(serve, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    client, script = await serve((502, "bad gateway", None), (200, "{}", None))
    with pytest.raises(MealieAPIError) as err:
        await client.request("POST", "/api/x", body={})
    assert err.value.status == 502 and len(script.seen) == 1


@pytest.mark.asyncio
async def test_auth_failures_are_distinct_and_never_leak_the_token(serve):
    client, _ = await serve((401, '{"detail": "bad SECRET token"}', None))
    with pytest.raises(MealieAuthError) as err:
        await client.request("GET", "/api/x")
    assert "SECRET" not in str(err.value) and "bad" in str(err.value)


@pytest.mark.asyncio
async def test_empty_204_returns_none_and_non_json_is_an_error(serve):
    client, _ = await serve((204, "", None), (200, "<html>", None))
    assert await client.request("DELETE", "/api/x/1") is None
    with pytest.raises(MealieAPIError, match="non-JSON"):
        await client.request("GET", "/api/y")


@pytest.mark.asyncio
async def test_unreachable_server_is_a_mealie_error_without_the_token(serve):
    client, _ = await serve()
    client._base_url = "http://127.0.0.1:1"
    with pytest.raises(MealieAPIError) as err:
        await client.request("POST", "/api/x", body={})
    assert err.value.status == 0 and "SECRET" not in str(err.value)
