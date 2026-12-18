// HTTP chunks are not SSE events. Keep unfinished frames until the next read.
export function createSSEParser(onEvent) {
  let buffer = "";
  let pendingCR = false;
  return {
    feed(text) {
      // Normalize CRLF even when the pair arrives in separate reads.
      for (const character of text) {
        if (pendingCR && character === "\n") { pendingCR = false; continue; }
        pendingCR = character === "\r";
        buffer += character === "\r" ? "\n" : character;
      }
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = "message";
        const data = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trimStart();
          if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }
        if (data.length) onEvent(event, JSON.parse(data.join("\n")));
      }
    },
  };
}

export async function readSSE(response, onEvent, onRawText = () => {}) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let terminal = false;
  const parser = createSSEParser((event, data) => {
    if (terminal) throw new Error("Received data after the stream ended.");
    if (event === "done" || event === "error") terminal = true;
    onEvent(event, data);
  });
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const text = decoder.decode(value, { stream: true });
      onRawText(text);
      parser.feed(text);
    }
    const remainder = decoder.decode();
    if (remainder) onRawText(remainder);
    parser.feed(remainder);
    if (!terminal) throw new Error("The stream ended early. The answer may be incomplete.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
