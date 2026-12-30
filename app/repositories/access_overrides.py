"""Charts an operator opened without being on the patient's care team, with the reason given."""

from typing import Any, Dict

from app.repositories.base import BaseRepository


class AccessOverrideRepository(BaseRepository):
    def __init__(self):
        super().__init__("access_overrides")

    async def create_indexes(self):
        await self.collection.create_index([("org_id", 1), ("patient_id", 1), ("at", -1)])

    async def add(self, entry: Dict[str, Any]) -> None:
        await self.collection.insert_one(dict(entry))
