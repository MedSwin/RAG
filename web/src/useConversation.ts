import { useEffect, useReducer, useRef } from "react";
import { ApiError, askPipeline, cancelRun, comparePipelines, currentSignIn, resumeRun, saveToken, SIGNED_IN_KEY, SignInRequired } from "./api.ts";
import type { SinglePipeline } from "./types.ts";
import { activeTurn, emptyConversation, reduce, restoreForSignIn, saveConversation } from "./conversation.ts";
import type { Pipeline } from "./types.ts";

const CONVERSATION_KEY = "medswin.conversation";

export function loadConversation() {
  try {
    const signIn = currentSignIn();
    const signedInBefore = sessionStorage.getItem(SIGNED_IN_KEY) !== null;
    return restoreForSignIn(sessionStorage.getItem(CONVERSATION_KEY) || "", signedInBefore, signIn);
  } catch {
    return emptyConversation();
  }
}

export type AskOptions = { pipeline: Pipeline; topK: number; replaces?: number };

/** Connects the conversation state to the server. One question runs at a time. */
export function useConversation(who: { userId: string; orgId: string }, onSignInNeeded: () => void) {
  const [conversation, dispatch] = useReducer(reduce, undefined, loadConversation);
  const inFlight = useRef<AbortController | null>(null);
  const lastId = useRef(0);
  useEffect(() => {
    lastId.current = conversation.turns.reduce((max, turn) => Math.max(max, turn.id), lastId.current);
    try {
      if (!conversation.turns.length && !conversation.patientId) sessionStorage.removeItem(CONVERSATION_KEY);
      else sessionStorage.setItem(CONVERSATION_KEY, saveConversation(conversation));
    } catch {
      // A full or blocked store must not stop the clinician asking the next question.
    }
  }, [conversation]);
  const active = activeTurn(conversation);

  /** Closing the connection is what tells the server to cancel the work. */
  function abort() {
    inFlight.current?.abort();
    inFlight.current = null;
  }
  useEffect(() => abort, []);

  /** A numbered run outlives its connection, so leaving a question has to cancel it by name. */
  function cancel() {
    if (active?.runId && active.pipeline !== "all") {
      const { id } = active;
      // The turn may be gone by then (new conversation, sign-out); the reducer then ignores this.
      void cancelRun(active.pipeline, active.runId, { user_id: active.userId, org_id: active.orgId }).catch(() => dispatch({ type: "stopUnconfirmed", id }));
    }
    abort();
  }

  async function finishAsk(id: number, controller: AbortController, work: () => Promise<void>) {
    try {
      await work();
    } catch (err) {
      // Stopped, signed out or moved to another patient: the turn is already closed.
      if (inFlight.current !== controller) return;
      if (err instanceof SignInRequired) {
        saveToken(null);
        dispatch({ type: "expire", id, message: `${err.message} Sign in, then try again; your question is kept.` });
        onSignInNeeded();
      } else if (err instanceof ApiError) {
        const retryAt = err.retryAfter ? Date.now() + err.retryAfter * 1000 : undefined;
        dispatch({ type: "fail", id, error: { kind: err.kind, message: err.message, retryable: err.retryable, retryAt } });
      } else {
        dispatch({ type: "fail", id, error: { kind: "error", message: "MedSwin's reply could not be read. Your question is kept; try again.", retryable: true } });
      }
    } finally {
      if (inFlight.current === controller) inFlight.current = null;
    }
  }

  useEffect(() => {
    const turn = activeTurn(conversation);
    if (!turn?.runId || turn.pipeline === "all" || inFlight.current) return;
    const controller = new AbortController();
    inFlight.current = controller;
    // The resumed stream replays from the start, so its first sentence replaces what was restored.
    let replayed = false;
    void finishAsk(turn.id, controller, async () => {
      const response = await resumeRun(
        turn.pipeline as SinglePipeline,
        turn.runId!,
        { user_id: turn.userId, org_id: turn.orgId },
        {
          onStatus: (stage, message) => dispatch({ type: "status", id: turn.id, stage, message }),
          onDelta: (text) => {
            dispatch({ type: "delta", id: turn.id, text, restart: !replayed });
            replayed ||= Boolean(text);
          },
        },
        controller.signal,
      );
      dispatch({ type: "final", id: turn.id, response });
    });
  }, []);

  async function ask(question: string, { pipeline, topK, replaces }: AskOptions) {
    if (active || !question) return;
    const id = ++lastId.current;
    const controller = new AbortController();
    inFlight.current = controller;
    const runId = pipeline === "all" ? undefined : crypto.randomUUID();
    dispatch({ type: "ask", id, question, pipeline, topK, replaces, startedAt: Date.now(), runId, ...who });
    const payload = {
      query: question,
      user_id: who.userId,
      org_id: who.orgId,
      patient_id: conversation.patientId || undefined,
    };
    await finishAsk(id, controller, async () => {
      if (pipeline === "all") {
        dispatch({ type: "compared", id, compare: await comparePipelines(payload, controller.signal) });
      } else {
        const response = await askPipeline(
          pipeline,
          { ...payload, session_id: conversation.sessionId, top_k: pipeline === "naive" ? topK : undefined, run_id: runId },
          {
            onStatus: (stage, message) => dispatch({ type: "status", id, stage, message }),
            onDelta: (text) => dispatch({ type: "delta", id, text }),
          },
          controller.signal,
        );
        dispatch({ type: "final", id, response });
      }
    });
  }

  return {
    conversation,
    active,
    ask,
    stop() {
      if (!active) return;
      dispatch({ type: "stop", id: active.id });
      cancel();
    },
    setPatient(patientId: string) {
      if (patientId.trim() !== conversation.patientId) cancel();
      dispatch({ type: "patient", patientId });
    },
    reset() {
      cancel();
      dispatch({ type: "reset" });
    },
    clear() {
      cancel();
      dispatch({ type: "clear" });
    },
  };
}
