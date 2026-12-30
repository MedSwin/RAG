// Runs the fallback page's script (web/public/index.html) in a VM against a fake DOM and a scripted fetch.
// Invoked by tests/test_fallback_page_ui.py; exits non-zero on the first failed check.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(path.join(here, '..', 'web/public/index.html'), 'utf8');
const script = html.slice(html.indexOf('<script>') + '<script>'.length, html.lastIndexOf('</script>'));
const enc = new TextEncoder();

let failures = 0;
function check(name, cond, detail = '') {
  if (cond) console.log(`ok   ${name}`);
  else {
    failures += 1;
    console.log(`FAIL ${name} ${detail}`);
  }
}

const json = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  clone() { return this; },
  json: async () => body,
  body: null,
});

// Server-sent events. `hold` keeps the stream open until the request is aborted, like a run in progress.
function sse(events, { hold = false, signal } = {}) {
  let c;
  const body = new ReadableStream({
    start(controller) {
      c = controller;
      for (const [name, data] of events) c.enqueue(enc.encode(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`));
      if (!hold) c.close();
      else if (signal) signal.addEventListener('abort', () => c.error(Object.assign(new Error('aborted'), { name: 'AbortError' })));
    },
  });
  return { ok: true, status: 200, headers: { get: () => null }, clone() { return this; }, json: async () => null, body };
}

const SECRET = 'CHART-SECRET-123';
const CHART_SENTENCE = `${SECRET} eGFR 40.`;
function finalFor(session, { answer = `Metformin can continue. ${CHART_SENTENCE}`, degraded = {}, passages = null } = {}) {
  const chartPassages = passages || [{ chunk_id: 'c1', source_type: 'EMR', doc_id: 'd', text: `${SECRET} eGFR 40`, calibrated_score: 0.9 }];
  return {
    pipeline: 'full',
    session_id: session,
    trace_id: 't-1',
    answer,
    answer_artifact: { rendered_text: answer, cited_chunk_ids: ['c1'], sentence_support: [{ chunk_id: 'c1', sentence: CHART_SENTENCE, support: 0.9 }, { chunk_id: 'g1', sentence: 'Metformin can continue.', support: 0.8 }], abstained: false },
    basis: { decision: 'answered', limitations: [] },
    policy_decision: { action: 'accept', grade: 'strong', gaps: [] },
    evidence_bundle: { passages: chartPassages },
    degraded_mode: degraded,
    uncertainty_level: 'low',
  };
}

// One page load: a fresh VM context with its own storage and a route table for the fake server.
function loadPage({ storage = new Map(), route = () => undefined } = {}) {
  const calls = [];
  const els = new Map();
  const formFields = new Set(['pipeline', 'query', 'patient', 'org', 'user', 'topk', 'token']);
  const tags = { query: 'textarea', pipeline: 'select' };
  const initial = { org: 'demo-org', user: 'clinician-1', topk: '5', pipeline: 'full' };
  const docHandlers = {};
  const docEl = { id: 'body' };
  function el(id) {
    if (!els.has(id)) {
      const e = {
        id,
        tagName: tags[id] || (formFields.has(id) ? 'input' : 'div'),
        inForm: formFields.has(id),
        value: initial[id] || '',
        textContent: '',
        hidden: id === 'signed-in',
        disabled: false,
        readOnly: false,
        open: false,
        handlers: {},
        attrs: {},
        _html: '',
      };
      Object.defineProperty(e, 'innerHTML', { get() { return this._html; }, set(v) { this._html = String(v); } });
      e.addEventListener = (type, fn) => { (e.handlers[type] ||= []).push(fn); };
      e.click = () => { if (e.onclick) e.onclick({ preventDefault() {} }); };
      e.focus = () => { doc.activeElement = e; };
      e.setAttribute = (k, v) => { e.attrs[k] = String(v); };
      e.closest = () => null;
      e.requestSubmit = () => el('form').onsubmit({ preventDefault() {} });
      e.querySelectorAll = () => [...els.values()].filter((x) => x.inForm);
      els.set(id, e);
    }
    return els.get(id);
  }
  const doc = {
    activeElement: docEl,
    getElementById: el,
    addEventListener(type, fn) { (docHandlers[type] ||= []).push(fn); },
  };
  const store = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  };
  async function fakeFetch(url, opts = {}) {
    const call = { url, method: opts.method || 'GET', headers: opts.headers || {}, body: opts.body ? JSON.parse(opts.body) : undefined, signal: opts.signal };
    calls.push(call);
    const res = await route(call);
    if (res === undefined) throw new Error(`unrouted ${call.method} ${url}`);
    return res;
  }
  const sandbox = {
    document: doc,
    sessionStorage: store,
    fetch: fakeFetch,
    crypto,
    AbortController,
    TextEncoder,
    TextDecoder,
    URLSearchParams,
    ReadableStream,
    atob,
    console,
    window: { location: { origin: 'http://localhost' } },
  };
  const ctx = vm.createContext(sandbox);
  vm.runInContext(script, ctx);
  const read = (expr) => vm.runInContext(expr, ctx);
  const idle = async () => {
    for (let i = 0; i < 500 && !read('inFlight === null'); i += 1) await new Promise((r) => setTimeout(r, 2));
  };
  const submit = async (question, { pipeline = 'full', patient = '' } = {}) => {
    el('pipeline').value = pipeline;
    el('query').value = question;
    el('patient').value = patient;
    el('form').onsubmit({ preventDefault() {} });
  };
  const escape = () => (el('query').handlers.keydown || []).forEach((fn) => fn({ key: 'Escape', preventDefault() {} }));
  return { ctx, el, calls, storage, read, idle, submit, escape, docHandlers, doc };
}

const isStream = (c) => c.method === 'POST' && c.url.endsWith('/chat/stream');
const isTrace = (c) => c.url.includes('/traces/');
const isCancel = (c) => c.method === 'POST' && c.url.includes('/chat/runs/') && c.url.endsWith('/cancel');

// 1. Streaming, session and the context-lost rule.
{
  let session = 's1';
  let nextFinal;
  const page = loadPage({
    route: (c) => {
      if (isStream(c)) return sse([['status', { stage: 'searching', message: 'Searching the evidence' }], ['delta', { text: 'Metformin can continue.' }], ['final', nextFinal || finalFor(session)]]);
      if (isTrace(c)) return json(200, { trace_id: 't-1' });
      return undefined;
    },
  });
  await page.submit('Can metformin continue?');
  await page.idle();
  const first = page.calls.find(isStream);
  check('streams to the same route as the React app', first && first.url === '/api/v1/pipelines/full/chat/stream', first && first.url);
  check('sends the run id in the header and the body', first && first.headers['X-Medswin-Run'] === first.body.run_id && /^[0-9a-f-]{36}$/.test(first.body.run_id));
  check('first question sends no session', first && first.body.session_id === undefined);
  check('final answer shows', page.el('out').innerHTML.includes('Metformin can continue.'));
  check('status is announced outside the answer', page.el('status').textContent === 'Answer ready.' && !page.el('out').innerHTML.includes('Answer ready.'));
  check('session is kept from the answer', page.read('conv.sessionId') === 's1');

  await page.submit('And with eGFR 40?');
  await page.idle();
  const second = page.calls.filter(isStream)[1];
  check('follow-up sends the session', second && second.body.session_id === 's1');
  check('follow-up in the same session has no context-lost notice', !page.el('out').innerHTML.includes('started a new session'));

  session = 's2';
  await page.submit('And in pregnancy?');
  await page.idle();
  check('a new session from the server shows the context-lost notice', page.el('out').innerHTML.includes('The server started a new session, so this answer did not take your earlier questions into account.'));
  check('the new session is then kept', page.read('conv.sessionId') === 's2');

  const stored = page.storage.get('medswin.fallback-conversation') || '';
  check('browser store has no chart text', !stored.includes(SECRET), stored.slice(0, 200));
  check('browser store keeps the guideline sentence of a finished answer', stored.includes('Metformin can continue.'));
  check('browser store marks where chart text was removed', stored.includes('[Chart text removed: not kept in this browser]') && !stored.includes(CHART_SENTENCE));
  check('browser store has no trace or partial text', !/"(trace|partial|compare)"/.test(stored));
  check('browser store keeps the session and the questions', stored.includes('"sessionId":"s2"') && stored.includes('And in pregnancy?'));

  const reloaded = loadPage({ storage: page.storage, route: () => undefined });
  await reloaded.idle();
  const restored = reloaded.el('out').innerHTML;
  check('a finished answer is restored after reload', restored.includes('Metformin can continue.') && restored.includes('answer with checks missing') === false);
  check('restored answer says chart text was removed', restored.includes('Chart text was removed from this saved answer. Ask again to see it in full.'));
  check('restored answer has no chart text', !restored.includes(SECRET));

  nextFinal = {
    ...finalFor('s2'),
    medication_safety: { current: ['chartdrugone'], proposed: ['metformin'], allergies: ['chartallergy'], alerts: [], chart_passages: 1 },
    answer_provenance: { unsupported_claims: [{ field: 'answer', sentence: 'Removed chart sentence.', reason: 'claim_verifier' }] },
    policy_decision: { action: 'accept', grade: 'strong', gaps: [], premise_check: { chunk_id: 'c1', claim: 'chartclaim', quote: 'chartquote' } },
  };
  await page.submit('And the chart lists?');
  await page.idle();
  const lists = page.storage.get('medswin.fallback-conversation') || '';
  check('browser store has no chart lists, removed sentences or chart quotes', !/chartdrugone|chartallergy|Removed chart sentence|chartclaim|chartquote/.test(lists));
  check('browser store keeps why a sentence was removed', lists.includes('claim_verifier'));

  nextFinal = finalFor('s3', { answer: 'Medication rule alert: metformin with contrast\nMetformin can continue.' });
  await page.submit('Alert check?');
  await page.idle();
  const out = page.el('out').innerHTML;
  // The transcript holds earlier answers, so the last turn's alert and answer are the ones compared.
  check('medication alert is drawn before the answer text', out.lastIndexOf('Medication alerts') >= 0 && out.lastIndexOf('Medication alerts') < out.lastIndexOf('<p class="answer">'));

  page.el('new-conversation').click();
  await page.submit('Fresh start?');
  await page.idle();
  const fresh = page.calls.filter(isStream).at(-1);
  check('new conversation sends no session', fresh && fresh.body.session_id === undefined);
  check('new conversation drops the old turns from the screen', !page.el('out').innerHTML.includes('And in pregnancy?'));
}

// 2. Escaping: a question with markup is shown as text.
{
  const page = loadPage({
    route: (c) => (isStream(c) ? sse([['final', finalFor('s9')]]) : isTrace(c) ? json(200, {}) : undefined),
  });
  await page.submit('<img src=x onerror=alert(1)> dose?');
  await page.idle();
  check('a question with markup is escaped', !page.el('out').innerHTML.includes('<img src=x') && page.el('out').innerHTML.includes('&lt;img src=x'));
}

// 3. Reload resumes a numbered run, and the stored turn carries no answer.
{
  const storage = new Map([
    ['medswin.fallback-conversation', JSON.stringify({ patientId: '', sessionId: 's1', turns: [{ id: 1, question: 'Q1', patient: '', pipeline: 'full', topK: 5, userId: 'clinician-1', orgId: 'demo-org', startedAt: Date.now(), runId: 'run-1', sentSessionId: 's1', contextLost: false, status: 'streaming' }] })],
  ]);
  const page = loadPage({
    storage,
    route: (c) => {
      if (c.method === 'GET' && c.url.includes('/chat/runs/run-1')) return sse([['status', { stage: 'writing', message: 'Writing the answer' }], ['delta', { text: 'Resumed answer.' }], ['final', finalFor('s1', { answer: 'Resumed answer.' })]]);
      if (isTrace(c)) return json(200, {});
      return undefined;
    },
  });
  await page.idle();
  const resume = page.calls.find((c) => c.method === 'GET');
  check('reload reattaches to the numbered run', resume && resume.url.startsWith('/api/v1/pipelines/full/chat/runs/run-1?') && resume.url.includes('user_id=clinician-1'), resume && resume.url);
  check('reattached answer is shown', page.el('out').innerHTML.includes('Resumed answer.'));
}

// 4. Cancel: the server is asked by run id, the connection closes, and the question stays in the box.
{
  const page = loadPage({
    route: (c) => {
      if (isStream(c)) return sse([['status', { stage: 'searching', message: 'Searching the evidence' }]], { hold: true, signal: c.signal });
      if (isCancel(c)) return json(200, { cancelled: true });
      return undefined;
    },
  });
  await page.submit('Stop me');
  await new Promise((r) => setTimeout(r, 10));
  check('while running the question is read-only, not disabled', page.el('query').readOnly === true && page.el('query').disabled === false);
  check('while running the patient field keeps focus (read-only, not disabled)', page.el('patient').readOnly === true && page.el('patient').disabled === false);
  check('while running the org field is not disabled', page.el('org').disabled === false);
  check('while running the Ask button is disabled and Cancel shows', page.el('btn').disabled === true && page.el('cancel').hidden === false);
  const runId = page.calls.find(isStream).body.run_id;
  page.el('cancel').click();
  await page.idle();
  const cancel = page.calls.find(isCancel);
  check('cancel goes to the server by run id', cancel && cancel.url === `/api/v1/pipelines/full/chat/runs/${runId}/cancel`, cancel && cancel.url);
  check('cancel sends the caller in the body', cancel && cancel.body.user_id === 'clinician-1' && cancel.body.org_id === 'demo-org');
  check('cancel message claims only what the page knows', page.el('error').textContent === 'Cancelled. The server was asked to stop.');
  check('cancel restores the form', page.el('query').readOnly === false && page.el('patient').readOnly === false && page.el('cancel').hidden === true);
  check('a cancelled question is kept in the conversation as stopped', page.read('conv.turns.at(-1).status') === 'stopped');
}

// 5. Escape cancels the running question the same way.
{
  const page = loadPage({
    route: (c) => {
      if (isStream(c)) return sse([], { hold: true, signal: c.signal });
      if (isCancel(c)) return json(200, { cancelled: true });
      return undefined;
    },
  });
  await page.submit('Escape me');
  await new Promise((r) => setTimeout(r, 10));
  page.escape();
  await page.idle();
  check('Escape sends the cancel request', page.calls.some(isCancel));
}

// 6. A 401 keeps the question in the box and does not keep the answers.
{
  const page = loadPage({
    route: (c) => (isStream(c) ? json(401, { detail: 'expired' }) : undefined),
  });
  await page.submit('Keep this question');
  await page.idle();
  check('401 puts the question back in the box', page.el('query').value === 'Keep this question');
  check('401 opens sign-in and says the question is kept', page.el('sign-in').open === true && page.el('error').textContent.includes('your question is kept'));
  check('401 keeps no answer in the conversation', page.read('conv.turns.length') === 0);
}

// 7. Degraded flags change the headline and say what did not run.
{
  const page = loadPage({
    route: (c) => (isStream(c) ? sse([['final', finalFor('s1', { degraded: { unverified: true } })]]) : isTrace(c) ? json(200, {}) : undefined),
  });
  await page.submit('Degraded?');
  await page.idle();
  const out = page.el('out').innerHTML;
  check('degraded answer headline says checks are missing', out.includes('answer with checks missing'));
  check('degraded answer names the check that did not run', out.includes('The claim verifier could not run'));
}

// 8. A server without the stream route is answered on the ordinary route.
{
  const page = loadPage({
    route: (c) => {
      if (isStream(c)) return json(404, { detail: 'not found' });
      if (c.method === 'POST' && c.url === '/api/v1/pipelines/full/chat') return json(200, finalFor('s1', { answer: 'Plain route answer.' }));
      if (isTrace(c)) return json(200, {});
      return undefined;
    },
  });
  await page.submit('Plain?');
  await page.idle();
  check('falls back to the ordinary route', page.el('out').innerHTML.includes('Plain route answer.'));
}

// 9. Compare: a pipeline with no result gets the note, and sends no session.
{
  const page = loadPage({
    route: (c) => (c.method === 'POST' && c.url === '/api/v1/pipelines/compare' ? json(200, { results: { full: finalFor(null) }, adjacent_diffs: {} }) : undefined),
  });
  await page.submit('Compare?', { pipeline: 'all' });
  await page.idle();
  const compare = page.calls.find((c) => c.url === '/api/v1/pipelines/compare');
  check('compare sends no session', compare && compare.body.session_id === undefined);
  check('compare marks the missing arm', page.el('out').innerHTML.includes('No result came back for this pipeline.'));
}

console.log(failures === 0 ? 'all fallback page checks passed' : `${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);
