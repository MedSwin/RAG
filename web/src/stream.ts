// Reads server-sent events from a fetch response. EventSource cannot be used: it cannot POST or
// send the bearer token.

export type ServerEvent = { event: string; data: string };

/** Feed text in any sized pieces; each complete event is passed to `onEvent` once. */
export function createEventParser(onEvent: (event: ServerEvent) => void) {
  let buffer = "";
  let name = "";
  let data: string[] = [];

  function line(text: string) {
    if (text === "") {
      if (data.length) onEvent({ event: name || "message", data: data.join("\n") });
      name = "";
      data = [];
      return;
    }
    if (text.startsWith(":")) return; // keep-alive comment
    const colon = text.indexOf(":");
    const field = colon < 0 ? text : text.slice(0, colon);
    const value = colon < 0 ? "" : text.slice(colon + 1).replace(/^ /, "");
    if (field === "event") name = value;
    else if (field === "data") data.push(value);
  }

  return {
    push(chunk: string) {
      buffer += chunk;
      let start = 0;
      for (let i = 0; i < buffer.length; i++) {
        const char = buffer[i];
        if (char !== "\n" && char !== "\r") continue;
        // A CR at the very end may be half of a CRLF: wait for the next chunk to know.
        if (char === "\r" && i === buffer.length - 1) break;
        line(buffer.slice(start, i));
        if (char === "\r" && buffer[i + 1] === "\n") i++;
        start = i + 1;
      }
      buffer = buffer.slice(start);
    },
  };
}

/** Read events until the body ends or `onEvent` returns true, then release the connection. */
export async function readEvents(body: ReadableStream<Uint8Array>, onEvent: (event: ServerEvent) => boolean): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let finished = false;
  const parser = createEventParser((event) => {
    if (!finished) finished = onEvent(event);
  });
  try {
    while (!finished) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.push(decoder.decode(value, { stream: true }));
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}
