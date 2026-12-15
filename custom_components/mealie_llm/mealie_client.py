"""Async client for the Mealie 3.x API.

Ported from rldiao/mealie-mcp-server, limited to recipes, meal plan, shopping
lists and the pantry ("on hand" foods). Methods return small JSON-ready dicts
so the LLM tools can hand them straight to the model.

Mealie quirks handled here:
- Recipes are created with a bare name (the answer is the slug) and then filled
  in with a PATCH; the create call takes nothing else.
- Meal plan PUT needs the entry's id, groupId and userId, so it is read first.
- Shopping item PUT/DELETE are bulk endpoints; single edits go through them.
- Foods, units, tags and categories are matched by name or created on demand.
- The pantry is a food's `householdsWithIngredientFood` list, of household
  *slugs* (not ids: ids are silently ignored).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from datetime import UTC, datetime
from typing import Any

import aiohttp
from yarl import URL

_LOGGER = logging.getLogger(__name__)

RETRY_STATUSES = {429, 502, 503, 504}
MAX_RETRIES = 3
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)
ENTRY_TYPES = ("breakfast", "lunch", "dinner", "side", "snack", "drink", "dessert")


class MealieAPIError(Exception):
    """Mealie answered with an error, or could not be reached."""

    def __init__(self, status: int, message: str) -> None:
        """Keep the HTTP status (0 when the server was unreachable)."""
        super().__init__(message)
        self.status = status


class MealieAuthError(MealieAPIError):
    """The token was rejected or lacks permission."""


class ValidationError(Exception):
    """The request was refused before anything was sent."""


def normalize_url(raw: str) -> str:
    """Reduce whatever was pasted to `scheme://host[:port]`."""
    raw = raw.strip()
    if "://" not in raw:
        raw = f"http://{raw}"
    url = URL(raw)
    if not url.host:
        raise ValueError("not a URL")
    return str(url.origin())


def _q(**kwargs: Any) -> list[tuple[str, str]]:
    """Query string pairs: None drops out, lists repeat, bools are lowercase."""
    pairs: list[tuple[str, str]] = []
    for key, value in kwargs.items():
        if value is None:
            continue
        for item in value if isinstance(value, (list, tuple)) else [value]:
            pairs.append((key, str(item).lower() if isinstance(item, bool) else str(item)))
    return pairs


def _backoff(attempt: int, retry_after: str | None) -> float:
    try:
        if retry_after:
            return min(float(retry_after), 30.0)
    except ValueError:
        pass
    return min(2**attempt, 8) + random.random() * 0.25


def _items(page: Any) -> list[dict[str, Any]]:
    """Paged endpoints answer {items: [...]}; a few answer a bare list."""
    if isinstance(page, dict):
        return page.get("items") or []
    return page or []


def _page(page: Any, slim) -> dict[str, Any]:
    """A paged response, slimmed, with a flag saying whether more exist."""
    if not isinstance(page, dict) or "items" not in page:
        return {"results": [slim(r) for r in _items(page)]}
    return {
        "count": page.get("total"),
        "has_more": bool(page.get("next")),
        "results": [slim(r) for r in page["items"]],
    }


def _name(obj: Any) -> str | None:
    return obj.get("name") if isinstance(obj, dict) else None


def _drop_none(body: dict[str, Any]) -> dict[str, Any]:
    """Mealie rejects null for fields it would happily default."""
    return {k: v for k, v in body.items() if v is not None}


# ------------------------------------------------------------------- slimming


def slim_overview(r: dict[str, Any]) -> dict[str, Any]:
    """A recipe as it appears in a search result."""
    return {
        "slug": r.get("slug"),
        "name": r.get("name"),
        "description": r.get("description") or None,
        "rating": r.get("rating"),
        "total_time": r.get("totalTime"),
        "servings": r.get("recipeServings") or r.get("recipeYieldQuantity"),
        "tags": [t.get("name") for t in r.get("tags") or []],
        "categories": [c.get("name") for c in r.get("recipeCategory") or []],
    }


def slim_recipe(r: dict[str, Any]) -> dict[str, Any]:
    """A recipe with its ingredients and steps, minus the noisy fields."""
    return {
        **slim_overview(r),
        "id": r.get("id"),
        "yield": r.get("recipeYield"),
        "prep_time": r.get("prepTime"),
        "cook_time": r.get("performTime"),
        "source_url": r.get("orgURL"),
        "last_made": r.get("lastMade"),
        "ingredients": [
            {
                "text": i.get("display") or i.get("note"),
                "quantity": i.get("quantity"),
                "unit": _name(i.get("unit")),
                "food": _name(i.get("food")),
                "note": i.get("note") or None,
            }
            for i in r.get("recipeIngredient") or []
        ],
        "steps": [s.get("text") for s in r.get("recipeInstructions") or []],
    }


def slim_meal(m: dict[str, Any]) -> dict[str, Any]:
    """A meal plan entry."""
    recipe = m.get("recipe") or {}
    return {
        "id": m.get("id"),
        "date": m.get("date"),
        "entry_type": m.get("entryType"),
        "title": m.get("title") or None,
        "note": m.get("text") or None,
        "scale": m.get("recipeScale"),
        "recipe_slug": recipe.get("slug"),
        "recipe": recipe.get("name"),
    }


def slim_food(f: dict[str, Any], household_slug: str | None = None) -> dict[str, Any]:
    """A food; on_hand is only known when the household slug is."""
    out = {
        "id": f.get("id"),
        "name": f.get("name"),
        "plural_name": f.get("pluralName"),
        "aisle": _name(f.get("label")),
        "aisle_id": f.get("labelId"),
    }
    if household_slug:
        out["on_hand"] = household_slug in (f.get("householdsWithIngredientFood") or [])
    return out


def slim_unit(u: dict[str, Any]) -> dict[str, Any]:
    """A unit of measure."""
    return {
        "id": u.get("id"),
        "name": u.get("name"),
        "plural_name": u.get("pluralName"),
        "abbreviation": u.get("abbreviation") or None,
    }


def slim_organizer(o: dict[str, Any]) -> dict[str, Any]:
    """A tag, category or aisle label."""
    return {"id": o.get("id"), "name": o.get("name"), "recipe_count": o.get("recipeCount")}


def slim_item(i: dict[str, Any]) -> dict[str, Any]:
    """A shopping list item."""
    return {
        "id": i.get("id"),
        "text": i.get("display") or i.get("note"),
        "quantity": i.get("quantity"),
        "unit": _name(i.get("unit")),
        "food": _name(i.get("food")),
        "note": i.get("note") or None,
        "checked": i.get("checked"),
        "aisle": _name(i.get("label")),
        "list_id": i.get("shoppingListId"),
    }


def slim_list(s: dict[str, Any]) -> dict[str, Any]:
    """A shopping list; items appear only when the list was fetched whole."""
    out = {"id": s.get("id"), "name": s.get("name")}
    if "listItems" in s:
        out["items"] = [slim_item(i) for i in s["listItems"]]
    return out


# --------------------------------------------------------------------- client


class MealieClient:
    """Talks to one Mealie instance with an API token."""

    def __init__(self, session: aiohttp.ClientSession, url: str, token: str) -> None:
        """Bind to a session (owned by the caller), a base URL and a token."""
        self._session = session
        self._base_url = normalize_url(url)
        self._token = token

    # ---------------------------------------------------------------- plumbing

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***") if self._token else text

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: list[tuple[str, str]] | None = None,
        body: Any = None,
    ) -> Any:
        """Send one request, retrying transient failures, and return the JSON."""
        url = f"{self._base_url}{path}"
        headers = {"Authorization": f"Bearer {self._token}"}
        for attempt in range(MAX_RETRIES + 1):
            try:
                async with self._session.request(
                    method, url, params=params, json=body, headers=headers,
                    timeout=REQUEST_TIMEOUT,
                ) as resp:
                    status, text = resp.status, await resp.text()
                    retry_after = resp.headers.get("Retry-After")
            except (aiohttp.ClientError, TimeoutError) as err:
                # Only reads are replayed: a write may have gone through.
                if method == "GET" and attempt < MAX_RETRIES:
                    await asyncio.sleep(_backoff(attempt, None))
                    continue
                raise MealieAPIError(
                    0, self._redact(f"Could not reach Mealie: {err}")
                ) from err
            # A POST that failed server-side may still have written.
            replayable = not (method == "POST" and status >= 500)
            if status in RETRY_STATUSES and attempt < MAX_RETRIES and replayable:
                await asyncio.sleep(_backoff(attempt, retry_after))
                continue
            if status >= 400:
                raise self._error(status, text)
            if status == 204 or not text:
                return None
            try:
                return json.loads(text)
            except ValueError as err:
                raise MealieAPIError(
                    status, self._redact(f"Mealie returned non-JSON: {text[:200]}")
                ) from err
        raise MealieAPIError(0, "Mealie request failed")  # pragma: no cover

    def _error(self, status: int, text: str) -> MealieAPIError:
        detail = text[:500]
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                detail = json.dumps(data.get("detail") or data)[:500]
        except ValueError:
            pass
        message = self._redact(f"Mealie returned {status}: {detail}")
        if status in (401, 403):
            return MealieAuthError(status, message)
        return MealieAPIError(status, message)

    async def validate(self) -> None:
        """Raise if the URL or token do not work (used by the config flow)."""
        await self.request("GET", "/api/users/self")

    async def _find(self, path: str, name: str) -> dict[str, Any] | None:
        """Match a food, unit, tag or category by name (case-insensitive)."""
        needle = name.strip().lower()
        page = await self.request("GET", path, params=_q(search=name.strip(), perPage=50))
        return next((r for r in _items(page) if (r.get("name") or "").lower() == needle), None)

    async def _find_or_create(self, path: str, name: str, cache: dict) -> dict[str, Any]:
        key = (path, name.strip().lower())
        if key not in cache:
            found = await self._find(path, name)
            if found is None:
                try:
                    found = await self.request("POST", path, body={"name": name.strip()})
                except MealieAPIError:
                    # Lost a race with another writer: theirs is as good as ours.
                    found = await self._find(path, name)
                    if found is None:
                        raise
            cache[key] = found
        return cache[key]

    async def _ids(self, path: str, names: list[str] | None) -> tuple[list[str], list[str]]:
        """Names to ids (exact match only). Unmatched names come back too."""
        ids, missing = [], []
        for name in names or []:
            hit = await self._find(path, name) if name.strip() else None
            if hit:
                ids.append(hit["id"])
            else:
                missing.append(name)
        return ids, missing

    async def _household_slug(self) -> str:
        return (await self.request("GET", "/api/households/self"))["slug"]

    async def _label_id(self, name: str, cache: dict) -> str:
        """An existing aisle label by name; unknown names are refused, not created."""
        if "labels" not in cache:
            data = await self.request("GET", "/api/groups/labels", params=_q(perPage=200))
            cache["labels"] = {r["name"]: r["id"] for r in _items(data)}
        for known, label_id in cache["labels"].items():
            if known.lower() == name.strip().lower():
                return label_id
        names = ", ".join(sorted(cache["labels"])) or "none"
        raise ValidationError(f"No label named '{name}'. Known labels: {names}.")

    async def _recipe_id(self, slug: str) -> str:
        return (await self.request("GET", f"/api/recipes/{slug}"))["id"]

    # ----------------------------------------------------------------- recipes

    async def search_recipes(
        self,
        query: str | None = None,
        tags: list[str] | None = None,
        categories: list[str] | None = None,
        foods: list[str] | None = None,
        require_all_tags: bool | None = None,
        require_all_foods: bool | None = None,
        order_by: str | None = None,
        order_direction: str | None = None,
        page: int | None = None,
        per_page: int | None = None,
    ) -> dict[str, Any]:
        """Search recipes, resolving tag, category and food names to ids."""
        t_ids, t_miss = await self._ids("/api/organizers/tags", tags)
        c_ids, c_miss = await self._ids("/api/organizers/categories", categories)
        f_ids, f_miss = await self._ids("/api/foods", foods)
        data = await self.request(
            "GET",
            "/api/recipes",
            params=_q(
                search=query, tags=t_ids, categories=c_ids, foods=f_ids,
                requireAllTags=require_all_tags, requireAllFoods=require_all_foods,
                orderBy=order_by, orderDirection=order_direction, page=page,
                perPage=per_page or 25,
            ),
        )
        out = _page(data, slim_overview)
        unmatched = {
            k: v for k, v in {"tags": t_miss, "categories": c_miss, "foods": f_miss}.items() if v
        }
        if unmatched:
            out["unmatched_names"] = unmatched
        return out

    async def get_recipe(self, slug: str) -> dict[str, Any]:
        """One recipe with ingredients and steps."""
        return slim_recipe(await self.request("GET", f"/api/recipes/{slug}"))

    async def _ingredients(self, rows: list[dict[str, Any]], cache: dict) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            if not (row.get("food") or row.get("note")):
                raise ValidationError("Each ingredient needs a food or a note.")
            food = (
                await self._find_or_create("/api/foods", row["food"], cache)
                if row.get("food")
                else None
            )
            unit = (
                await self._find_or_create("/api/units", row["unit"], cache)
                if row.get("unit")
                else None
            )
            out.append(
                {
                    "quantity": row.get("quantity", 0), "unit": unit, "food": food,
                    "note": row.get("note", ""),
                }
            )
        return out

    async def _recipe_fields(self, f: dict[str, Any]) -> dict[str, Any]:
        """Tool arguments to a Mealie recipe PATCH body (only what was given)."""
        cache: dict = {}
        body: dict[str, Any] = {}
        for src, dst in (
            ("name", "name"), ("description", "description"), ("servings", "recipeServings"),
            ("yield_text", "recipeYield"), ("prep_time", "prepTime"),
            ("cook_time", "performTime"), ("total_time", "totalTime"),
            ("source_url", "orgURL"),
        ):
            if f.get(src) is not None:
                body[dst] = f[src]
        if f.get("ingredients") is not None:
            body["recipeIngredient"] = await self._ingredients(f["ingredients"], cache)
        if f.get("instructions") is not None:
            body["recipeInstructions"] = [
                {"title": "", "text": t, "ingredientReferences": []} for t in f["instructions"]
            ]
        for src, dst, path in (
            ("tags", "tags", "/api/organizers/tags"),
            ("categories", "recipeCategory", "/api/organizers/categories"),
        ):
            if f.get(src) is not None:
                body[dst] = [await self._find_or_create(path, n, cache) for n in f[src]]
        return body

    async def create_recipe(self, name: str, **fields: Any) -> dict[str, Any]:
        """Create a recipe: a bare create, then a PATCH with the details."""
        body = await self._recipe_fields(fields)
        slug = await self.request("POST", "/api/recipes", body={"name": name})
        if not isinstance(slug, str):
            raise MealieAPIError(0, f"Mealie did not return a recipe slug: {slug!r}")
        if body:
            return slim_recipe(await self.request("PATCH", f"/api/recipes/{slug}", body=body))
        return await self.get_recipe(slug)

    async def update_recipe(self, slug: str, **fields: Any) -> dict[str, Any]:
        """Change only the given fields. Lists replace the existing ones."""
        body = await self._recipe_fields(fields)
        if not body:
            raise ValidationError("Give at least one field to change.")
        return slim_recipe(await self.request("PATCH", f"/api/recipes/{slug}", body=body))

    async def import_recipe_from_url(
        self, url: str, include_tags: bool | None = None
    ) -> dict[str, Any]:
        """Scrape a page with Mealie's own scraper and save the result."""
        slug = await self.request(
            "POST", "/api/recipes/create/url",
            body=_drop_none({"url": url, "includeTags": include_tags}),
        )
        if not isinstance(slug, str):
            raise ValidationError(f"Mealie could not import {url}.")
        return await self.get_recipe(slug)

    async def mark_recipe_made(self, slug: str, date: str | None = None) -> dict[str, Any]:
        """Record that a recipe was cooked (now, or on a date)."""
        stamp = f"{date}T12:00:00" if date else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")
        await self.request("PATCH", f"/api/recipes/{slug}/last-made", body={"timestamp": stamp})
        # Only the household view of a recipe carries lastMade.
        done = await self.request("GET", f"/api/households/self/recipes/{slug}")
        return {"slug": slug, "name": done.get("name"), "last_made": done.get("lastMade")}

    async def list_tags(
        self, query: str | None = None, page: int | None = None, per_page: int | None = None
    ) -> dict[str, Any]:
        """Recipe tags."""
        data = await self.request(
            "GET", "/api/organizers/tags",
            params=_q(search=query, page=page, perPage=per_page or 50),
        )
        return _page(data, slim_organizer)

    async def list_categories(
        self, query: str | None = None, page: int | None = None, per_page: int | None = None
    ) -> dict[str, Any]:
        """Recipe categories."""
        data = await self.request(
            "GET", "/api/organizers/categories",
            params=_q(search=query, page=page, perPage=per_page or 50),
        )
        return _page(data, slim_organizer)

    # --------------------------------------------------------- foods and units

    async def list_foods(
        self, query: str | None = None, page: int | None = None, per_page: int | None = None
    ) -> dict[str, Any]:
        """Foods, with whether each is on hand."""
        hslug = await self._household_slug()
        data = await self.request(
            "GET", "/api/foods", params=_q(search=query, page=page, perPage=per_page or 25)
        )
        return _page(data, lambda f: slim_food(f, hslug))

    async def list_units(
        self, query: str | None = None, page: int | None = None, per_page: int | None = None
    ) -> dict[str, Any]:
        """Measurement units."""
        data = await self.request(
            "GET", "/api/units", params=_q(search=query, page=page, perPage=per_page or 50)
        )
        return _page(data, slim_unit)

    async def set_food_label(self, food: str, label: str) -> dict[str, Any]:
        """Put a known food in an aisle, so its shopping items sort there."""
        found = await self._find("/api/foods", food)
        if not found:
            raise ValidationError(f"No food named '{food}'. Check list_foods.")
        label_id = await self._label_id(label, {})
        body = {
            k: found[k] for k in ("id", "name", "pluralName", "description") if found.get(k) is not None
        }
        body["labelId"] = label_id
        body["householdsWithIngredientFood"] = found.get("householdsWithIngredientFood") or []
        return slim_food(await self.request("PUT", f"/api/foods/{found['id']}", body=body))

    async def list_labels(self) -> dict[str, Any]:
        """Aisle labels that foods and shopping items can carry."""
        data = await self.request("GET", "/api/groups/labels", params=_q(perPage=200))
        return _page(data, slim_organizer)

    async def parse_ingredient(self, text: str) -> dict[str, Any]:
        """Split a line like '2 cups flour' into quantity, unit and food."""
        resp = await self.request(
            "POST", "/api/parser/ingredient", body={"parser": "nlp", "ingredient": text}
        )
        row = resp["ingredient"]
        return {
            "quantity": row.get("quantity"),
            "unit": _name(row.get("unit")),
            "food": _name(row.get("food")),
            "note": row.get("note") or None,
        }

    # ------------------------------------------------------------------- pantry

    async def list_pantry(self) -> dict[str, Any]:
        """Foods marked as on hand for the household."""
        # Mealie cannot filter foods by household, so read them all and filter here.
        hslug = await self._household_slug()
        found: list[dict[str, Any]] = []
        for page in range(1, 51):
            data = await self.request(
                "GET", "/api/foods", params=_q(page=page, perPage=200, orderBy="name")
            )
            found += [
                f for f in _items(data) if hslug in (f.get("householdsWithIngredientFood") or [])
            ]
            if not data.get("next"):
                break
        return {"count": len(found), "results": [slim_food(f, hslug) for f in found]}

    async def set_pantry(self, foods: list[str], on_hand: bool = True) -> dict[str, Any]:
        """Mark foods (by name, created if missing) as on hand or not."""
        hslug = await self._household_slug()
        cache: dict = {}
        out = []
        for name in foods:
            food = await self._find_or_create("/api/foods", name, cache)
            households = [h for h in food.get("householdsWithIngredientFood") or [] if h != hslug]
            if on_hand:
                households.append(hslug)
            body = {
                k: food[k]
                for k in ("id", "name", "pluralName", "description", "labelId")
                if food.get(k) is not None
            }
            body["householdsWithIngredientFood"] = households
            saved = await self.request("PUT", f"/api/foods/{food['id']}", body=body)
            out.append(slim_food(saved, hslug))
        return {"foods": out}

    # --------------------------------------------------------------- meal plan

    async def get_mealplans(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        page: int | None = None,
        per_page: int | None = None,
    ) -> dict[str, Any]:
        """Meal plan entries, optionally within a date range."""
        data = await self.request(
            "GET",
            "/api/households/mealplans",
            params=_q(
                start_date=start_date, end_date=end_date, page=page,
                perPage=per_page or 50, orderBy="date", orderDirection="asc",
            ),
        )
        return _page(data, slim_meal)

    async def get_todays_mealplan(self) -> dict[str, Any]:
        """What is planned for today."""
        data = await self.request("GET", "/api/households/mealplans/today")
        return {"results": [slim_meal(m) for m in data]}

    async def _plan_body(self, e: dict[str, Any]) -> dict[str, Any]:
        recipe_id = None
        if e.get("recipe_slug"):
            recipe_id = await self._recipe_id(e["recipe_slug"])
        elif not e.get("title"):
            raise ValidationError("A meal plan entry needs a recipe_slug or a title.")
        entry_type = e.get("entry_type") or "dinner"
        if entry_type not in ENTRY_TYPES:
            raise ValidationError(f"entry_type must be one of {', '.join(ENTRY_TYPES)}.")
        return _drop_none(
            {
                "date": e["date"], "entryType": entry_type, "title": e.get("title"),
                "text": e.get("note"), "recipeId": recipe_id, "recipeScale": e.get("scale"),
            }
        )

    async def create_mealplan(self, **entry: Any) -> dict[str, Any]:
        """Add one entry, from a recipe or a free-text title."""
        body = await self._plan_body(entry)
        return slim_meal(await self.request("POST", "/api/households/mealplans", body=body))

    async def bulk_create_mealplans(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Create many entries; one failure does not stop the rest."""
        created, failed = [], []
        for index, entry in enumerate(entries):
            try:
                created.append(await self.create_mealplan(**entry))
            except (MealieAPIError, ValidationError, TypeError) as err:
                failed.append({"index": index, "error": str(err)})
        return {"created": created, "failed": failed}

    async def update_mealplan(self, id: int, **fields: Any) -> dict[str, Any]:
        """Change only the given fields of an entry."""
        if not fields:
            raise ValidationError("Give at least one field to change.")
        cur = await self.request("GET", f"/api/households/mealplans/{id}")
        keys = ("id", "groupId", "userId", "date", "entryType", "title", "text",
                "recipeId", "recipeScale")
        body = {k: cur[k] for k in keys}
        if "recipe_slug" in fields:
            slug = fields["recipe_slug"]
            body["recipeId"] = await self._recipe_id(slug) if slug else None
        for src, dst in (
            ("date", "date"), ("entry_type", "entryType"), ("title", "title"),
            ("note", "text"), ("scale", "recipeScale"),
        ):
            if fields.get(src) is not None:
                body[dst] = fields[src]
        if body["entryType"] not in ENTRY_TYPES:
            raise ValidationError(f"entry_type must be one of {', '.join(ENTRY_TYPES)}.")
        return slim_meal(await self.request("PUT", f"/api/households/mealplans/{id}", body=body))

    async def delete_mealplan(self, id: int) -> dict[str, Any]:
        """Remove an entry."""
        await self.request("DELETE", f"/api/households/mealplans/{id}")
        return {"deleted": id}

    # ---------------------------------------------------------------- shopping

    async def list_shopping_lists(self) -> dict[str, Any]:
        """All shopping lists."""
        data = await self.request("GET", "/api/households/shopping/lists", params=_q(perPage=100))
        return _page(data, slim_list)

    async def create_shopping_list(self, name: str) -> dict[str, Any]:
        """A new, empty list."""
        data = await self.request("POST", "/api/households/shopping/lists", body={"name": name})
        return slim_list(data)

    async def get_shopping_list(self, id: str) -> dict[str, Any]:
        """One list with all its items."""
        return slim_list(await self.request("GET", f"/api/households/shopping/lists/{id}"))

    async def add_shopping_items(
        self, list_id: str, items: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Add items by name; a name that matches a known food is linked to it."""
        body = []
        cache: dict = {}
        for item in items:
            row: dict[str, Any] = {
                "shoppingListId": list_id,
                "quantity": item.get("quantity", 1),
                "note": item["name"],
            }
            food = await self._find("/api/foods", item["name"])
            if food:
                row.update(foodId=food["id"], note="")
            if item.get("unit"):
                unit = await self._find("/api/units", item["unit"])
                if unit:
                    row["unitId"] = unit["id"]
                else:
                    row["note"] = f"{item['unit']} {item['name']}"
                    row.pop("foodId", None)
            if item.get("label"):
                row["labelId"] = await self._label_id(item["label"], cache)
            body.append(row)
        resp = await self.request("POST", "/api/households/shopping/items/create-bulk", body=body)
        return {"added": [slim_item(i) for i in resp.get("createdItems") or []]}

    async def update_shopping_item(
        self,
        id: str,
        note: str | None = None,
        quantity: float | None = None,
        checked: bool | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Edit one item, or tick it off."""
        done = await self.check_shopping_items(
            [id], checked=checked, note=note, quantity=quantity, label=label
        )
        return done["updated"][0]

    async def check_shopping_items(
        self,
        ids: list[str],
        checked: bool | None = True,
        note: str | None = None,
        quantity: float | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Tick off (or un-tick) several items at once."""
        if checked is None and note is None and quantity is None and label is None:
            raise ValidationError("Give at least one field to change.")
        label_id = await self._label_id(label, {}) if label else None
        body = []
        for item_id in ids:
            cur = await self.request("GET", f"/api/households/shopping/items/{item_id}")
            keys = ("id", "shoppingListId", "quantity", "note", "checked", "foodId",
                    "unitId", "labelId")
            row = {k: cur[k] for k in keys if k in cur}
            for key, value in (("checked", checked), ("note", note), ("quantity", quantity),
                               ("labelId", label_id)):
                if value is not None:
                    row[key] = value
            body.append(row)
        resp = await self.request("PUT", "/api/households/shopping/items", body=body)
        return {"updated": [slim_item(i) for i in resp.get("updatedItems") or []]}

    async def delete_shopping_items(self, ids: list[str]) -> dict[str, Any]:
        """Remove items from their lists."""
        await self.request("DELETE", "/api/households/shopping/items", params=_q(ids=ids))
        return {"deleted": ids}

    async def add_recipe_to_shopping_list(
        self, list_id: str, recipe_slug: str, scale: float | None = None
    ) -> dict[str, Any]:
        """Put a recipe's ingredients on a list."""
        rid = await self._recipe_id(recipe_slug)
        resp = await self.request(
            "POST",
            f"/api/households/shopping/lists/{list_id}/recipe/{rid}",
            body={"recipeIncrementQuantity": scale or 1},
        )
        return slim_list(resp)

    async def remove_recipe_from_shopping_list(
        self, list_id: str, recipe_slug: str, scale: float | None = None
    ) -> dict[str, Any]:
        """Take a recipe's ingredients back off a list."""
        rid = await self._recipe_id(recipe_slug)
        resp = await self.request(
            "POST",
            f"/api/households/shopping/lists/{list_id}/recipe/{rid}/delete",
            body={"recipeDecrementQuantity": scale or 1},
        )
        return slim_list(resp)
