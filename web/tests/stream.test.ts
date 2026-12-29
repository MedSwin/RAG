import assert from "node:assert/strict";
import { test } from "node:test";
import { createEventParser, readEvents, type ServerEvent } from "../src/stream.ts";

function parseChunks(...chunks: string[]): ServerEvent[] {
  const events: ServerEvent[] = [];
  const parser = createEventParser((event) => events.push(event));
  for (const chunk of chunks) parser.push(chunk);
  return events;
}

const WIRE =
  ': keep-alive\n\nevent: status\ndata: {"stage":"searching","message":"Searching"}\n\n' +
  'event: delta\ndata: {"text":"Metformin is renally cleared."}\n\n' +
  'event: final\ndata: {"answer":"Done","trace_id":"t1"}\n\n';

const EXPECTED = [
  { event: "status", data: '{"stage":"searching","message":"Searching"}' },
  { event: "delta", data: '{"text":"Metformin is renally cleared."}' },
  { event: "final", data: '{"answer":"Done","trace_id":"t1"}' },
];

test("events are read and keep-alive comments are ignored", () => {
  assert.deepEqual(parseChunks(WIRE), EXPECTED);
});

test("the result is the same wherever the network splits the text", () => {
  for (let cut = 1; cut < WIRE.length; cut++) {
    assert.deepEqual(parseChunks(WIRE.slice(0, cut), WIRE.slice(cut)), EXPECTED, `split at ${cut}`);
  }
  assert.deepEqual(parseChunks(...WIRE), EXPECTED, "one character at a time");
});

test("CRLF line endings work, including a split between CR and LF", () => {
  const crlf = WIRE.replaceAll("\n", "\r\n");
  assert.deepEqual(parseChunks(crlf), EXPECTED);
  assert.deepEqual(parseChunks(...crlf), EXPECTED);
});

test("an event cut off before its blank line is not delivered", () => {
  assert.deepEqual(parseChunks('event: final\ndata: {"answer":"half'), []);
  assert.deepEqual(parseChunks('event: final\ndata: {"answer":"whole"}\n'), []);
});

test("a keep-alive between the lines of one event does not break it", () => {
  assert.deepEqual(parseChunks('event: delta\n: still here\ndata: {"text":"a"}\n\n'), [
    { event: "delta", data: '{"text":"a"}' },
  ]);
});

function bodyOf(bytes: Uint8Array, size: number): ReadableStream<Uint8Array> {
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at + size));
      at += size;
    },
  });
}

test("a multi-byte character split across network chunks is kept whole", async () => {
  const bytes = new TextEncoder().encode('event: delta\ndata: {"text":"eGFR ≥ 45 µmol – naïve"}\n\n');
  for (const size of [1, 2, 3, 7]) {
    const events: ServerEvent[] = [];
    await readEvents(bodyOf(bytes, size), (event) => {
      events.push(event);
      return false;
    });
    assert.equal(JSON.parse(events[0].data).text, "eGFR ≥ 45 µmol – naïve", `chunk size ${size}`);
  }
});

test("reading stops when the handler says it is finished, and releases the connection", async () => {
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(WIRE + 'event: delta\ndata: {"text":"late"}\n\n'));
    },
    cancel() {
      cancelled = true;
    },
  });
  const seen: string[] = [];
  await readEvents(body, (event) => {
    seen.push(event.event);
    return event.event === "final";
  });
  assert.deepEqual(seen, ["status", "delta", "final"]);
  assert.equal(cancelled, true);
});
