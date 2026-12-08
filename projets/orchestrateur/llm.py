"""Client LLM multi-fournisseurs unifié (Anthropic, OpenAI/compatible, Gemini) sans dépendance externe.

Rôle :
- Parler nativement vision (images PNG/JPEG) + appels d'outils (tool calling) aux API REST officielles
  via `urllib.request`, avec retry exponentiel sur erreurs transitoires (429 / 5xx).
- Gérer l'élagage automatique des vieilles images dans l'historique (`prune_images`) pour garder une
  mémoire de travail visuelle propre et éviter la saturation du contexte.
- Compter précisément les tokens (entrée/sortie) et la latence de chaque appel pour la trace.

Variables d'environnement :
  ANTHROPIC_API_KEY, OPENAI_API_KEY (+ OPENAI_BASE_URL optionnel), GEMINI_API_KEY
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    images: list[str] = field(default_factory=list)


@dataclass
class Message:
    role: str  # "user" | "assistant" | "tool"
    text: str = ""
    images: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    raw_stop_reason: str = ""


DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
}


def _encode_image(path: str) -> tuple[str, str]:
    p = Path(path)
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return mime, b64


def extract_json(text: str) -> dict[str, Any]:
    """Extrait un objet JSON d'une réponse LLM (JSON pur ou bloc ```json ... ```)."""
    s = (text or "").strip()
    # 1. Bloc fenced ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        return json.loads(m.group(1))
    # 2. Premier { jusqu'au dernier }
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j != -1 and j > i:
        return json.loads(s[i : j + 1])
    raise ValueError(f"aucun objet JSON valide trouvé dans la réponse : {s[:240]!r}")


def prune_old_images(messages: list[Message], keep_last: int = 2) -> list[Message]:
    """Retourne une copie superficielle de l'historique en ne gardant que les `keep_last` dernières images.

    Préserve toujours les images du tout premier message utilisateur (image(s) de référence du sujet).
    """
    # Collecte les emplacements d'images (hors message 0)
    slots: list[tuple[int, str, int]] = []
    for mi, msg in enumerate(messages):
        if mi == 0:
            continue
        for ii in range(len(msg.images)):
            slots.append((mi, "msg", ii))
        for ti, tr in enumerate(msg.tool_results):
            for ii in range(len(tr.images)):
                slots.append((mi, f"tr:{ti}", ii))

    if len(slots) <= keep_last:
        return messages

    drop = set(slots[:-keep_last]) if keep_last > 0 else set(slots)
    out: list[Message] = []
    for mi, msg in enumerate(messages):
        if mi == 0:
            out.append(msg)
            continue
        new_imgs = [img for ii, img in enumerate(msg.images) if (mi, "msg", ii) not in drop]
        new_trs = []
        for ti, tr in enumerate(msg.tool_results):
            kept_ti = [img for ii, img in enumerate(tr.images) if (mi, f"tr:{ti}", ii) not in drop]
            new_trs.append(ToolResult(tr.call_id, tr.name, tr.content, kept_ti))
        out.append(Message(msg.role, msg.text, new_imgs, msg.tool_calls, new_trs))
    return out


class LLMClient:
    """Client unifié pour Anthropic, OpenAI (ou compatible) et Gemini."""

    def __init__(
        self,
        provider: str = "anthropic",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_s: int = 180,
    ):
        self.provider = provider.lower().strip()
        if self.provider not in ("anthropic", "openai", "gemini"):
            raise ValueError(f"fournisseur inconnu « {provider} » : anthropic | openai | gemini")
        self.model = model or DEFAULT_MODELS[self.provider]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.base_url = (base_url or "").rstrip("/")

        env_map = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        self.api_key = api_key or os.environ.get(env_map[self.provider], "")
        if self.provider == "openai" and not self.base_url:
            self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if self.provider == "anthropic" and not self.base_url:
            self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        if self.provider == "gemini" and not self.base_url:
            self.base_url = os.environ.get(
                "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
            ).rstrip("/")

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        keep_last_images: int = 2,
    ) -> LLMResponse:
        """Envoie un tour de conversation (avec élagage automatique des anciennes images)."""
        pruned = prune_old_images(messages, keep_last=keep_last_images)
        t0 = time.time()
        if self.provider == "anthropic":
            resp = self._call_anthropic(system, pruned, tools)
        elif self.provider == "openai":
            resp = self._call_openai(system, pruned, tools, json_mode=json_mode)
        else:
            resp = self._call_gemini(system, pruned, tools, json_mode=json_mode)
        resp.latency_s = round(time.time() - t0, 2)
        return resp

    def _http_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"HTTP {e.code} ({self.provider}) : {raw[:600]}")
                if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise last_err from e
            except urllib.error.URLError as e:
                last_err = RuntimeError(f"erreur réseau ({self.provider}) : {e}")
                if attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise last_err from e
        raise last_err or RuntimeError("échec HTTP inconnu")

    # ------------------------------------------------------------------ Anthropic

    def _call_anthropic(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]] | None
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY manquante dans l'environnement")
        api_msgs = []
        for m in messages:
            if m.role == "user":
                blocks: list[dict[str, Any]] = []
                for p in m.images:
                    mime, b64 = _encode_image(p)
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}})
                if m.text:
                    blocks.append({"type": "text", "text": m.text})
                api_msgs.append({"role": "user", "content": blocks or [{"type": "text", "text": " "}]})
            elif m.role == "assistant":
                blocks = []
                if m.text:
                    blocks.append({"type": "text", "text": m.text})
                for tc in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args})
                api_msgs.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                blocks = []
                for tr in m.tool_results:
                    if tr.images:
                        cblocks: list[dict[str, Any]] = [{"type": "text", "text": tr.content}]
                        for p in tr.images:
                            mime, b64 = _encode_image(p)
                            cblocks.append(
                                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
                            )
                        blocks.append({"type": "tool_result", "tool_use_id": tr.call_id, "content": cblocks})
                    else:
                        blocks.append({"type": "tool_result", "tool_use_id": tr.call_id, "content": tr.content})
                api_msgs.append({"role": "user", "content": blocks})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system,
            "messages": api_msgs,
        }
        if tools:
            payload["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools
            ]

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = self._http_json(f"{self.base_url}/v1/messages", headers, payload)
        texts, calls = [], []
        for b in data.get("content", []):
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append(ToolCall(id=b["id"], name=b["name"], args=b.get("input") or {}))
        usage = data.get("usage") or {}
        return LLMResponse(
            text="\n".join(texts).strip(),
            tool_calls=calls,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            raw_stop_reason=str(data.get("stop_reason", "")),
        )

    # ------------------------------------------------------------------ OpenAI / compatible

    def _call_openai(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]] | None, json_mode: bool
    ) -> LLMResponse:
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise RuntimeError("OPENAI_API_KEY manquante dans l'environnement")
        api_msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "user":
                if m.images:
                    parts: list[dict[str, Any]] = []
                    if m.text:
                        parts.append({"type": "text", "text": m.text})
                    for p in m.images:
                        mime, b64 = _encode_image(p)
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                    api_msgs.append({"role": "user", "content": parts})
                else:
                    api_msgs.append({"role": "user", "content": m.text})
            elif m.role == "assistant":
                msg_d: dict[str, Any] = {"role": "assistant", "content": m.text or None}
                if m.tool_calls:
                    msg_d["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.args, ensure_ascii=False)},
                        }
                        for tc in m.tool_calls
                    ]
                api_msgs.append(msg_d)
            elif m.role == "tool":
                pending_imgs: list[str] = []
                for tr in m.tool_results:
                    api_msgs.append({"role": "tool", "tool_call_id": tr.call_id, "content": tr.content})
                    pending_imgs.extend(tr.images)
                if pending_imgs:
                    parts = [{"type": "text", "text": "Rendu(s) produit(s) par l'outil précédent :"}]
                    for p in pending_imgs:
                        mime, b64 = _encode_image(p)
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                    api_msgs.append({"role": "user", "content": parts})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": api_msgs,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
                }
                for t in tools
            ]
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._http_json(f"{self.base_url}/chat/completions", headers, payload)
        choice = data["choices"][0]
        msg_out = choice["message"]
        calls = []
        for tc in msg_out.get("tool_calls") or []:
            fn = tc["function"]
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            calls.append(ToolCall(id=tc["id"], name=fn["name"], args=args))
        usage = data.get("usage") or {}
        return LLMResponse(
            text=(msg_out.get("content") or "").strip(),
            tool_calls=calls,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            raw_stop_reason=str(choice.get("finish_reason", "")),
        )

    # ------------------------------------------------------------------ Gemini

    def _call_gemini(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]] | None, json_mode: bool
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY manquante dans l'environnement")
        contents = []
        for m in messages:
            if m.role == "user":
                parts: list[dict[str, Any]] = []
                for p in m.images:
                    mime, b64 = _encode_image(p)
                    parts.append({"inlineData": {"mimeType": mime, "data": b64}})
                if m.text:
                    parts.append({"text": m.text})
                contents.append({"role": "user", "parts": parts})
            elif m.role == "assistant":
                parts = []
                if m.text:
                    parts.append({"text": m.text})
                for tc in m.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.args}})
                contents.append({"role": "model", "parts": parts})
            elif m.role == "tool":
                parts = []
                for tr in m.tool_results:
                    try:
                        parsed = json.loads(tr.content)
                    except Exception:
                        parsed = {"result": tr.content}
                    if not isinstance(parsed, dict):
                        parsed = {"result": parsed}
                    parts.append({"functionResponse": {"name": tr.name, "response": parsed}})
                    for p in tr.images:
                        mime, b64 = _encode_image(p)
                        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
                contents.append({"role": "user", "parts": parts})

        gen_cfg: dict[str, Any] = {"temperature": self.temperature, "maxOutputTokens": self.max_tokens}
        if json_mode and not tools:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        data = self._http_json(url, {"Content-Type": "application/json"}, payload)
        cand = (data.get("candidates") or [{}])[0]
        parts_out = (cand.get("content") or {}).get("parts") or []
        texts, calls = [], []
        for idx, p in enumerate(parts_out):
            if "text" in p:
                texts.append(p["text"])
            elif "functionCall" in p:
                fc = p["functionCall"]
                calls.append(ToolCall(id=f"gem_{idx}_{fc['name']}", name=fc["name"], args=fc.get("args") or {}))
        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            text="\n".join(texts).strip(),
            tool_calls=calls,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            raw_stop_reason=str(cand.get("finishReason", "")),
        )
