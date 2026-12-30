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
        # Rows written by hand may hold the FHIR reference; a practitioner's identity is the bare id.
        ids = [user_id] if "/" in user_id else [user_id, f"Practitioner/{user_id}"]
        row = await self.collection.find_one(
            {"org_id": org_id, "user_id": {"$in": ids}, "patient_id": patient_id}
        )
        return row is not None
