"""Agentic audit L3: the normalising model cannot widen the required facets the gate depends on."""

from app.medswin.normalize import QueryNormalizer
from app.schemas.evidence import QuerySpec
from app.schemas.facets import ClinicalFacet


def _merged(model_facet):
    normalizer = QueryNormalizer.__new__(QueryNormalizer)
    spec = QuerySpec(canonical_terms=["metformin"], facets=[model_facet])
    facets = normalizer.build_facets("Is metformin first-line?", spec, {}, None)
    return {facet.name: facet for facet in facets}


def test_generic_model_keywords_do_not_widen_a_required_facet():
    model = ClinicalFacet(
        name="evidence_quality",
        keywords=["the", "patients", "treatment", "of", "metformin", "glycaemic", "a", "b"],
        weight=50.0,
    )
    facet = _merged(model)["evidence_quality"]
    assert facet.required is True
    added = set(facet.keywords) - {"grade", "evidence", "trial", "review", "recommendation", "version"}
    assert added == {"metformin", "glycaemic"}
    assert facet.weight <= 2.0


def test_at_most_six_model_keywords_join_a_required_facet():
    model = ClinicalFacet(name="evidence_quality", keywords=[f"term{i}x" for i in range(20)])
    facet = _merged(model)["evidence_quality"]
    assert len(facet.keywords) == 6 + 6


def test_a_model_only_facet_keeps_its_keywords_and_is_optional():
    model = ClinicalFacet(name="renal_dosing", keywords=["egfr", "dose", "patients"], weight=9.0, required=True)
    facet = _merged(model)["renal_dosing"]
    assert facet.required is False and facet.weight == 2.0
    assert "patients" in facet.keywords
