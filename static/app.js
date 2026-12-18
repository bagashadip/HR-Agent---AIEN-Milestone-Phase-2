import { readSSE } from "/static/sse.mjs?v=3";  // SSE reader from the W3D2 lab

const chat = document.querySelector("#chat");
const welcome = document.querySelector("#welcome");
const greeting = document.querySelector("#greeting");
const form = document.querySelector("#composer");
const input = document.querySelector("#message");
const send = document.querySelector("#send");
const user = document.querySelector("#user");

const TOOL_LABELS = {
  search_hr_policy: "Mencari dokumen kebijakan",
  get_my_leave_balance: "Mengecek saldo cuti",
  prepare_leave_request: "Memvalidasi & menyiapkan proposal",
  create_hr_ticket: "Membuat tiket HR",
};
const LEAVE_NAMES = { annual: "Cuti tahunan", sick: "Cuti sakit", parental: "Cuti orang tua" };
const CITE = /\[[A-Z]+-[A-Z]+-\d{3}\]/;

let conversationId = newId();
let busy = false;

function newId() { return crypto.randomUUID().slice(0, 8); }
function headers() { return { "Content-Type": "application/json", "Authorization": `Bearer ${user.value}` }; }

// Server errors are not always JSON (e.g. a plain "Internal Server Error"), so never assume they are.
async function readBody(response) {
  const text = await response.text();
  try { return JSON.parse(text); } catch { return { detail: text || response.statusText }; }
}

// Always build nodes with textContent, never innerHTML: model output must not run as HTML.
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function nearBottom() { return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80; }
function scrollDown(force = false) { if (force || nearBottom()) chat.scrollTop = chat.scrollHeight; }

function mark() {
  const m = el("span", "mark");
  m.append(el("b", "", ">"), el("i", "", "_"));
  return m;
}

/** Final render: **bold** and [HR-XXX-000] citations as small pills. */
function renderText(target, text) {
  const nodes = [];
  for (const part of text.split(/(\*\*[^*]+\*\*|\[[A-Z]+-[A-Z]+-\d{3}\])/g)) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**")) nodes.push(el("strong", "", part.slice(2, -2)));
    else if (CITE.test(part) && part.length < 20) nodes.push(el("span", "cite", part.slice(1, -1)));
    else nodes.push(document.createTextNode(part));
  }
  target.replaceChildren(...nodes);
}

/**
 * Typewriter: the server sends text in uneven bursts. We queue it and reveal it at a steady pace,
 * a few characters per frame (more when the queue is long), each piece fading in.
 */
function typewriter(target) {
  let queue = "";
  let finished = false;
  let resolveDrained;
  const drained = new Promise(resolve => { resolveDrained = resolve; });

  function frame() {
    if (queue) {
      const take = Math.max(1, Math.ceil(queue.length / 14));
      target.append(el("span", "piece", queue.slice(0, take)));
      queue = queue.slice(take);
      scrollDown();
    }
    if (finished && !queue) return resolveDrained();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  return {
    push(text) { queue += text; },
    finish() { finished = true; return drained; },
  };
}

/* ---------- Message building ---------- */
function addUser(text) {
  welcome.hidden = true;
  chat.append(el("div", "msg user", text));
  scrollDown(true);
}

function addBot() {
  const msg = el("div", "msg bot");
  const who = el("div", "who");
  who.append(mark(), document.createTextNode("HR AGENT"));
  const thinking = el("div", "thinking");
  thinking.append(el("div", "shimmer", "Sedang berpikir…"));
  const answer = el("div", "answer");
  msg.append(who, thinking, answer);
  chat.append(msg);
  scrollDown(true);
  return { msg, thinking, answer };
}

function addStep(thinking, name) {
  finishSteps(thinking);
  const step = el("div", "step");
  step.append(el("span", "spin"), el("span", "", TOOL_LABELS[name] ?? name));
  thinking.append(step);
  scrollDown();
}

function finishSteps(thinking) {
  thinking.querySelectorAll(".step:not(.done)").forEach(step => step.classList.add("done"));
}

function formatDate(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString("id-ID", { day: "numeric", month: "short", year: "numeric" });
}

function proposalCard(p) {
  const card = el("div", "proposal");
  const head = el("div", "proposal-head");
  head.append(el("span", "", "// PROPOSAL CUTI"), el("code", "", p.request_id));

  const details = el("dl");
  for (const [label, value] of [
    ["JENIS", LEAVE_NAMES[p.leave_type] ?? p.leave_type],
    ["TANGGAL", `${formatDate(p.start_date)} – ${formatDate(p.end_date)}`],
    ["DURASI", `${p.business_days} hari kerja`],
    ["SISA SALDO", `${p.balance_after} hari`],
  ]) details.append(el("dt", "", label), el("dd", "", value));

  const foot = el("div", "proposal-foot");
  const button = el("button", "btn", "Konfirmasi pengajuan");
  button.type = "button";
  button.insertAdjacentHTML("beforeend",  // static icon markup, no user data
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>');
  const hint = el("p", "hint", "Belum diajukan · proposal berlaku 15 menit");
  button.onclick = async () => {
    button.disabled = true;
    button.firstChild.textContent = "Mengirim…";
    const response = await fetch(`/leave-requests/${p.request_id}/confirm`, { method: "POST", headers: headers() });
    const body = await readBody(response);
    if (response.ok) {
      button.replaceWith(el("div", "confirmed", "✓ Terkirim · menunggu tinjauan manajer"));
      hint.remove();
    } else {
      button.disabled = false;
      button.firstChild.textContent = "Coba lagi";
      hint.textContent = body.detail;
      hint.classList.add("error-text");
    }
  };
  foot.append(button, hint);
  card.append(head, details, foot);
  return card;
}

function sourcesRow(citations) {
  const row = el("div", "sources");
  for (const c of citations) {
    const chip = el("span", "source");
    chip.append(el("b", "", c.document_id), document.createTextNode(c.title));
    row.append(chip);
  }
  return row;
}

/* ---------- One question -> streamed answer ---------- */
async function ask(message) {
  if (busy || !message.trim()) return;
  busy = true;
  updateSend();
  addUser(message);

  const { msg, thinking, answer } = addBot();
  const writer = typewriter(answer);
  let fullText = "";
  let result = null;
  let follow = true;  // keep following the answer unless the user scrolled up to read

  try {
    const response = await fetch("/chat/stream", {
      method: "POST",
      headers: { ...headers(), "Accept": "text/event-stream" },
      body: JSON.stringify({ message, conversation_id: conversationId }),
    });
    if (!response.ok) throw new Error((await readBody(response)).detail);

    await readSSE(response, (event, data) => {
      if (event === "tool") addStep(thinking, data.name);
      else if (event === "delta") {
        if (!fullText) {  // first words: stop "thinking", start the caret
          finishSteps(thinking);
          thinking.classList.add("collapsed");
          answer.classList.add("streaming");
        }
        fullText += data.text;
        writer.push(data.text);
      } else if (event === "done") result = data;
      else if (event === "error") throw new Error(data.message);
    });

    await writer.finish();               // let the typewriter catch up before formatting
    follow = nearBottom();               // decide before the card makes the chat taller
    answer.classList.remove("streaming");
    renderText(answer, fullText);
    if (!thinking.querySelector(".step")) thinking.remove();
    if (result?.proposal) msg.append(proposalCard(result.proposal));
    if (result?.citations.length) msg.append(sourcesRow(result.citations));
  } catch (error) {
    await writer.finish();
    answer.classList.remove("streaming");
    finishSteps(thinking);
    thinking.classList.add("collapsed");
    msg.append(el("div", "error-text", error.message));
  } finally {
    scrollDown(follow);
    busy = false;
    updateSend();
    input.focus();
  }
}

/* ---------- Composer ---------- */
function updateSend() { send.disabled = busy || !input.value.trim(); }

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = input.value;
  input.value = "";
  autosize();
  ask(message);
});
input.addEventListener("input", () => { autosize(); updateSend(); });
input.addEventListener("keydown", (event) => {
  // Enter sends, Shift+Enter makes a new line.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); form.requestSubmit(); }
});
document.querySelectorAll(".chip").forEach(chip => chip.addEventListener("click", () => ask(chip.textContent)));

/* ---------- Session ---------- */
async function loadUser() {
  try {
    const response = await fetch("/me", { headers: headers() });
    const body = await readBody(response);
    greeting.textContent = response.ok ? `Halo, ${body.name.split(" ")[0]}.` : "Halo.";
  } catch {
    greeting.textContent = "Halo.";  // server offline: the first question will show the error
  }
}

function resetConversation() {
  if (busy) return;
  conversationId = newId();
  chat.replaceChildren(welcome);
  welcome.hidden = false;
  loadUser();
  input.focus();
}

document.querySelector("#reset").onclick = resetConversation;
user.onchange = resetConversation;  // switching user never reuses the other user's chat

updateSend();
loadUser();
