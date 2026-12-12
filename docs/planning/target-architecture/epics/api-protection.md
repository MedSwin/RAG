# Epic: Organisation-scoped API
Covers: CAP-10, CAP-12
Initiative: I-3

## Story S-api-1: Local-only access when authentication is off
Status: built
Verify: with ENABLE_AUTH false, a request from another host gets 403 and a request from 127.0.0.1 succeeds.

## Story S-api-2: Clinicians cannot set evidence trust or write other collections
Status: built
Verify: as a clinician, store a chunk with source_type CPG and see 403; store a LIT chunk with source_reliability 1.0 and see the server's value kept.

## Story S-api-3: Refuse hosted generation outside evaluation
Status: built
Verify: start the app with CLOUD_MODE true and ALLOW_HOSTED_MODELS false and see startup refused naming ADR 0001.

## Story S-api-4: Bound request size and stop echoing input in errors
Status: ready
Verify: post a 5 MB body and see 413; post an invalid query and see a 422 that does not repeat the submitted text.

## Story S-api-5: One error format and safe headers
Status: draft
Verify: every 4xx and 5xx response is application/problem+json with type, title, status and trace ID, and responses carry no-store and nosniff.
