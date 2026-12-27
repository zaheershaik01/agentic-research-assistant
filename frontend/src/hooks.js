import { useCallback, useEffect, useRef, useState } from "react";

/** Run one API call at a time with loading state, elapsed seconds, and cancel support. */
export function useRequest() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const controller = useRef(null);
  const timer = useRef(null);

  const stopTimer = () => {
    clearInterval(timer.current);
    timer.current = null;
  };

  const run = useCallback(async (task) => {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setLoading(true);
    setError("");
    setElapsed(0);
    const started = Date.now();
    stopTimer();
    timer.current = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    try {
      return await task(current.signal);
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message || "Something went wrong.");
      return null;
    } finally {
      if (controller.current === current) {
        stopTimer();
        setLoading(false);
        controller.current = null;
      }
    }
  }, []);

  const cancel = useCallback(() => {
    controller.current?.abort();
    controller.current = null;
    stopTimer();
    setLoading(false);
  }, []);

  useEffect(() => () => {
    controller.current?.abort();
    stopTimer();
  }, []);

  return { run, cancel, loading, error, setError, elapsed };
}

/** useState mirrored to localStorage; storage failures fall back to memory only. */
export function usePersistentState(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      const saved = localStorage.getItem(key);
      return saved !== null ? JSON.parse(saved) : initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Private windows may block storage; the UI still works.
    }
  }, [key, value]);
  return [value, setValue];
}

export const formatElapsed = (seconds) =>
  seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;

const newId = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;

/** Saved chats for the sidebar's Recents list; `activeId` null means a fresh, unsaved chat. */
export function useConversations() {
  const [conversations, setConversations] = usePersistentState("ara-conversations", []);
  const [activeId, setActiveId] = useState(null);

  const start = useCallback(
    (firstMessage) => {
      const id = newId();
      const title = firstMessage.replace(/\s+/g, " ").trim().slice(0, 80);
      setConversations((current) => [{ id, title, messages: [], updatedAt: Date.now() }, ...current]);
      setActiveId(id);
      return id;
    },
    [setConversations]
  );

  const append = useCallback(
    (id, message) =>
      setConversations((current) =>
        current
          .map((chat) =>
            chat.id === id ? { ...chat, messages: [...chat.messages, message], updatedAt: Date.now() } : chat
          )
          .sort((a, b) => b.updatedAt - a.updatedAt)
      ),
    [setConversations]
  );

  const remove = useCallback(
    (id) => {
      setConversations((current) => current.filter((chat) => chat.id !== id));
      setActiveId((current) => (current === id ? null : current));
    },
    [setConversations]
  );

  const active = conversations.find((chat) => chat.id === activeId) ?? null;
  return { conversations, active, activeId, open: setActiveId, start, append, remove };
}
