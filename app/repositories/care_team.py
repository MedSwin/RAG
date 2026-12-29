"""Care-team membership: which clinician may ask about which patient."""

from app.repositories.base import BaseRepository


class CareTeamRepository(BaseRepository):
    def __init__(self):
        super().__init__("care_team")

    async def create_indexes(self):
        await self.collection.create_index(
            [("org_id", 1), ("user_id", 1), ("patient_id", 1)],
            unique=True,
        )

    async def is_member(self, org_id: str, user_id: str, patient_id: str) -> bool:
        row = await self.collection.find_one(
            {"org_id": org_id, "user_id": user_id, "patient_id": patient_id}
        )
        return row is not None
