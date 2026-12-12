"""API version signals (API audit F-19). The policy is in docs/API.md, "Versioning and deprecation".

- The URL major (/api/v1) is the API version a client depends on. Additions keep it.
- CONTRACT_VERSION is the chat response schema's revision within /api/v1: the minor rises for an
  addition, the major only together with a new URL major.
- The release version (settings.VERSION, /health "version", the spec's info.version) names the build.
"""

# 2.1: ChatResponse.session_id added (API audit F-20).
# 2.2: AnswerArtifact.sentence_support added (story S-basis-3).
CONTRACT_VERSION = "2.2"
