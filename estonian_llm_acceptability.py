# -*- coding: utf-8 -*-
"""Eesti keele lausete vastuvõetavuse hindamise katse suurte keelemudelitega.

Paigalda vajalikud paketid ja määra API-võtmed kasutusjuhendi järgi.
Käsureal kuvatakse vaikimisi katse eelvaade; katse käivitab --run.
Skripti saab kasutada ka Google Colabis.
"""

# Laadi vajalikud teegid ja funktsioonid

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd

# Vajalikud kaustad ja failid: asukohad on väljendatud skriptifaili suhtes.
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "LLM_sisend"
OUTPUT_DIR = BASE_DIR / "LLM_valjund"  # tulemuste kaust luuakse automaatselt

STIMULUS_FILES = {
    "A": INPUT_DIR / "stimuli_listA.csv",
    "B": INPUT_DIR / "stimuli_listB.csv",
}
PRESCRIPTIVISM_FILE = INPUT_DIR / "prescr_sentences.txt"
TASK_PROMPT_FILE = INPUT_DIR / "task_prompt.txt"
FORMAT_PROMPT_FILE = INPUT_DIR / "format_prompt.txt"
PRESCRIPTIVISM_PROMPT_FILE = INPUT_DIR / "prescriptivism_prompt.txt"

# Iga teenusepakkuja tulemused salvestatakse ühte kausta.
PROVIDER_FOLDERS = {"openai": "OpenAI_GPT", "anthropic": "Anthropic_Claude", "google": "Google_Gemini"}

# Mudelid ja mudelipõhised arutlusseaded
# Katse jaoks vali mudelid, muutes vastava mudeli välja enabled (True/False).
# Teise mudeli kasutamisel kontrolli ka selle API toetatud arutlus- ja temperatuuriseadeid.
MODELS = [
    {
        "provider": "openai",
        "model": "gpt-5.5",
        "enabled": True,
        "reasoning_params": {
            "off_low": {"reasoning_effort": "none"},
            "on_high": {"reasoning_effort": "xhigh"},
        },
    },
    {
        "provider": "anthropic",
        "model": "claude-opus-4-6",
        "enabled": True,
        "reasoning_params": {
            "off_low": {"thinking": {"type": "disabled"}},
            "on_high": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}},
        },
    },
    {
        "provider": "google",
        "model": "gemini-3.1-pro-preview",
        "enabled": True,
        "reasoning_params": {
            "off_low": {"thinking_level": "low"},
            "on_high": {"thinking_level": "high"},
        },
    },
]

# Katsetingimused: None tähendab, et temperatuuri parameetrit API-päringusse ei lisata.
EXPERIMENT_CONDITIONS = [
    {"label": "reasoningoff_temp0", "reasoning_label": "off_low", "temperature_label": "temp0", "temperature": 0.0},
    {"label": "reasoningoff_tempdefault", "reasoning_label": "off_low", "temperature_label": "default", "temperature": None},
    {"label": "reasoningon_tempdefault", "reasoning_label": "on_high", "temperature_label": "default", "temperature": None},
]
CONDITIONS_TO_RUN = ["reasoningoff_temp0", "reasoningoff_tempdefault", "reasoningon_tempdefault"]

# Katsekorduste arv ja muud seaded
# Viis katsekorda mudeli, listi ja katsetingimuse kohta.
# Väiksema mahuga eelkatseks või API-kulude vähendamiseks võib arvu vähendada.
# Varieeruvuse hindamiseks ja suurema valimi saamiseks võib arvu suurendada.
N_RUNS_PER_CELL = 5
LISTS_TO_RUN = ["A", "B"]  # vali ["A"], ["B"] või ["A", "B"]
# Gemini reasoningoff tähendab tegelikult madalat arutlemistaset (low),
# reasoningon kõrget taset (high); tähised on analüüsiks kõigil mudelitel samad.
CSV_SEPARATOR = ";"  # (üks CSV iga katse kohta)

# Mudelipõhised väljundi- ja põhjenduspiirangud
MAX_OUTPUT_TOKENS = 8000
GEMINI_MAX_OUTPUT_TOKENS = 8192
MAX_EXPLANATION_WORDS = {"openai": 30, "anthropic": 30, "google": 15}

# Paus API-päringute vahel (sekundites)
REQUEST_SLEEP_SECONDS = 0.2

# Korduskatsete arv pärast esimest ebaõnnestunud päringut
MAX_RETRIES = 0

# Kvoodi- või päringupiirangu korral katkesta selle mudeli ülejäänud päringud.
STOP_RUN_ON_QUOTA_ERROR = True

# Viipade mallid ja JSON-skeemid
SENTENCE_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "hinnang": {"type": "integer", "minimum": 1, "maximum": 7},
        "pohjendus": {"type": "string"},
        "kindlus": {"type": "integer", "minimum": 0, "maximum": 10}
    },
    "required": ["hinnang", "pohjendus", "kindlus"],
}

PRESCRIPTIVISM_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "hinnang": {"type": "integer", "minimum": 1, "maximum": 7},
        "pohjendus": {"type": "string"},
        "kindlus": {"type": "integer", "minimum": 0, "maximum": 10}
    },
    "required": ["hinnang", "pohjendus", "kindlus"],
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def build_sentence_prompt(sentence: str, task_prompt: str, format_prompt: str) -> str:
    sentence_block = f"""
lause: {sentence}
""".strip()
    return f"{task_prompt}\n\n{format_prompt}\n\n{sentence_block}"


def adapt_word_limit(prompt: str, provider: str) -> str:
    """Kohanda originaalviipa Gemini 15-sõnalisele põhjendusele."""
    return prompt.replace("kuni 30 sõna", f"kuni {MAX_EXPLANATION_WORDS[provider]} sõna")


def build_prescriptivism_prompt(claim: str, prescriptivism_prompt: str) -> str:
    return f"{prescriptivism_prompt}\n{claim}"


# Andmete laadimine ja juhuslikustamine
# Loe sisse stiimulifail ja kontrolli kohustuslikke välju.
def load_stimuli(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    required = {"item_id", "phase", "stimulus_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df

# Eralda kaks harjutuslauset, mida näidatakse alati alguses, 
# juhuslikusta ülejäänud katselausete järjekord
# ning lisa katselaused harjutuslausete järele.
def ordered_trials(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    practice = df[df["phase"].astype(str).str.lower().eq("test")].copy()
    experiment = df[df["phase"].astype(str).str.lower().eq("experiment")].copy()
    experiment = experiment.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out = pd.concat([practice, experiment], ignore_index=True)
    out["presentation_order"] = range(1, len(out) + 1)
    out["is_practice"] = out["phase"].astype(str).str.lower().isin(["test"])
    return out

# Loe preskriptiivsusväited reahaaval.
def load_prescriptivism_claims(path: Path) -> list[dict[str, str]]:
    claims = [line.strip() for line in read_text(path).splitlines() if line.strip()]
    return [
        {"claim_id": f"prescr_{idx:02d}", "claim_text": claim}
        for idx, claim in enumerate(claims, start=1)
    ]

# Kontrolli valitud loendite ja viipade failide olemasolu.
def check_input_files() -> None:
    """Peata katse, kui vajalikud sisendfailid puuduvad."""
    expected_files = [
        *(STIMULUS_FILES[label] for label in LISTS_TO_RUN),
        PRESCRIPTIVISM_FILE,
        TASK_PROMPT_FILE,
        FORMAT_PROMPT_FILE,
        PRESCRIPTIVISM_PROMPT_FILE,
    ]
    missing = [str(path) for path in expected_files if not path.exists()]
    if missing:
        joined = "\n- ".join(missing)
        raise FileNotFoundError(
            "Some input files are missing. Check BASE_DIR and file names:\n"
            f"- {joined}"
        )

# Kuva katse maht enne API-päringute tegemist.
def preview_experiment_size() -> None:
    """Kuva planeeritud API-päringute arv enne katse käivitamist."""
    check_input_files()
    enabled_models = [m for m in MODELS if m.get("enabled", True)]
    n_sentence_trials = sum(len(load_stimuli(STIMULUS_FILES[x])) for x in LISTS_TO_RUN)
    n_prescr_claims = len(load_prescriptivism_claims(PRESCRIPTIVISM_FILE))

    model_condition_count = sum(
        len(conditions_for_model(model_cfg))
        for model_cfg in enabled_models
    )
    sentence_calls = model_condition_count * N_RUNS_PER_CELL * n_sentence_trials
    prescr_calls = (
        model_condition_count
        * N_RUNS_PER_CELL
        * len(LISTS_TO_RUN)
        * n_prescr_claims
    )
    total_calls = sentence_calls + prescr_calls
    print("Planned experiment size")
    print(f"- Enabled models: {len(enabled_models)}")
    print(f"- Lists: {', '.join(LISTS_TO_RUN)}")
    print("- Experimental conditions actually run by model:")
    for model_cfg in enabled_models:
        labels = [c["label"] for c in conditions_for_model(model_cfg)]
        print(f"  - {model_cfg['provider']}/{model_cfg['model']}: {', '.join(labels)}")
    print(f"- Runs per model/list/condition cell: {N_RUNS_PER_CELL}")
    print(f"- Sentence-rating API calls: {sentence_calls}")
    print(f"- Prescriptivism API calls: {prescr_calls}")
    print(f"- Total API calls: {total_calls}")


def conditions_for_model(model_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Seo valitud katsetingimused konkreetse mudeli API-seadetega."""
    return [
        {
            **condition,
            "extra_params": model_cfg["reasoning_params"][condition["reasoning_label"]],
        }
        for condition in EXPERIMENT_CONDITIONS
        if condition["label"] in CONDITIONS_TO_RUN
    ]


def make_seed(model: str, list_label: str, temp_label: str, run_index: int) -> int:
    key = f"{model}|{list_label}|{temp_label}|{run_index}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)

# JSON-vastuste parsimine ja valideerimine
class QuotaExhaustedError(RuntimeError):
    """API teatas kvoodi või päringupiirangu ammendumisest."""


def is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "resource_exhausted" in text
        or "quota exceeded" in text
        or "retrydelay" in text
        or "429" in text
    )


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty model response; check raw response and finish reason")
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))



def validate_rating_payload(
    payload: dict[str, Any],
    *,
    require_explanation: bool,
    max_explanation_words: int,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Payload is not a JSON object")

    allowed_keys = {"hinnang", "pohjendus", "kindlus"}
    unexpected = set(payload.keys()) - allowed_keys
    if unexpected:
        raise ValueError(f"Unexpected JSON keys: {sorted(unexpected)}")

    rating = payload.get("hinnang")
    if not isinstance(rating, int) or not 1 <= rating <= 7:
        raise ValueError(f"Invalid rating: {rating!r}")

    confidence = payload.get("kindlus")
    if confidence is None:
        raise ValueError("Missing required field: kindlus")
    if not isinstance(confidence, int) or not 0 <= confidence <= 10:
        raise ValueError(f"Invalid confidence rating: {confidence!r}")

    explanation = str(payload.get("pohjendus", "")).strip()
    if require_explanation:
        if not explanation:
            raise ValueError("Empty explanation")
        if len(explanation.split()) > max_explanation_words:
            explanation = " ".join(explanation.split()[:max_explanation_words])
            print(f"Warning: explanation truncated to {max_explanation_words} words")

    return {
        "hinnang": rating,
        "pohjendus": explanation if require_explanation else None,
        "kindlus": confidence,
    }

def parse_and_validate_response(
    raw: str,
    *,
    require_explanation: bool,
    provider: str,
) -> dict[str, Any]:
    # Gemini puhul säilita algse skripti diagnostika ja JSON-i eraldamise loogika.
    text = str(raw).strip() if provider == "google" else raw.strip()
    if provider == "google" and not text:
        raise ValueError("Empty model response")

    # Eemalda võimalik Markdowni koodiplokk.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    # Kui otsene parsimine ebaõnnestub, proovi tekstist JSON-objekt leida.
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        pattern = r"\{.*\}" if provider == "google" else r"\{[^{}]*\}"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            payload = json.loads(match.group(0))
        elif provider == "google":
            preview = text[:500].replace("\n", "\\n")
            raise ValueError(f"Could not parse JSON. Raw response starts with: {preview}") from exc
        else:
            raise

    if provider == "google" and isinstance(payload, dict) and "_gemini_error" in payload:
        diagnostic_preview = json.dumps(payload, ensure_ascii=False, default=str)[:1000]
        raise ValueError(diagnostic_preview)

    return validate_rating_payload(
        payload, require_explanation=require_explanation,
        max_explanation_words=MAX_EXPLANATION_WORDS[provider],
    )


# API-kliendid
def get_secret(name: str) -> str | None:
    """Loe API-võti esmalt Colabi salavõtmete hulgast, seejärel keskkonnamuutujatest."""
    try:
        from google.colab import userdata

        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name)


def call_openai(
    model: str,
    prompt: str,
    temperature: float | None,
    schema: dict[str, Any],
    extra_params: dict[str, Any] | None = None,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=get_secret("OPENAI_API_KEY"))
    kwargs: dict[str, Any] = {
        "model": model,
        "input": prompt,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if extra_params:
        kwargs.update(extra_params)
        # Responses API kasutab pesastatud reasoning effort parameetrit.
        effort = kwargs.pop("reasoning_effort", None)
        if effort is not None:
            kwargs["reasoning"] = {"effort": effort}
            if effort != "none":
                kwargs.pop("temperature", None)
    try:
        response = client.responses.create(
            **kwargs,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "rating_response",
                    "schema": schema,
                    "strict": True,
                }
            },
        )
        return response.output_text
    except TypeError:
        # Varuvariant vanema SDK või Responses API toeta mudeli korral.
        messages = [{"role": "user", "content": prompt}]
        chat_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "response_format": {"type": "json_object"},
        }
        if temperature is not None:
            chat_kwargs["temperature"] = temperature
        if extra_params:
            chat_kwargs.update(extra_params)
            if extra_params.get("reasoning_effort") not in (None, "none"):
                chat_kwargs.pop("temperature", None)
        response = client.chat.completions.create(**chat_kwargs)
        return response.choices[0].message.content or ""


def call_anthropic(model: str, prompt: str, temperature: float | None, extra_params: dict[str, Any] | None = None,) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"))
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if extra_params:
        kwargs.update(extra_params)
    response = client.messages.create(**kwargs)
    parts = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts)

def gemini_compatible_schema(schema):
    """Teisenda JSON-skeem Gemini toetatud alamhulgaks."""
    return {
        "type": "object",
        "properties": {
            "hinnang": {"type": "integer"},
            "pohjendus": {"type": "string"},
            "kindlus": {"type": "integer"},
        },
        "required": ["hinnang", "pohjendus", "kindlus"]
    }

def call_google(
    model: str,
    prompt: str,
    temperature: float | None,
    schema: dict[str, Any],
    extra_params: dict[str, Any] | None = None,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=get_secret("GOOGLE_API_KEY"))
    config_kwargs: dict[str, Any] = {
        "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
        "response_mime_type": "application/json",
        "response_schema": gemini_compatible_schema(schema),
    }

    if extra_params and "thinking_level" in extra_params:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level = extra_params["thinking_level"]
        )

    if temperature is not None:
        config_kwargs["temperature"] = temperature
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    # Kui Gemini tagastas juba parsitud JSON-objekti.
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return json.dumps(parsed, ensure_ascii=False)

    # Kui Gemini tagastas JSON-teksti.
    text = getattr(response, "text", None)
    if text:
        return text

    # Kui Gemini ei tagastanud kasutatavat teksti: salvesta diagnostika.
    try:
        diagnostic = response.model_dump()
    except Exception:
        diagnostic = repr(response)

    return json.dumps(
        {
            "_gemini_error": "Gemini returned no text",
            "_diagnostic": diagnostic,
        },
        ensure_ascii = False,
        default = str,
    )


def call_model(
    provider: str,
    model: str,
    prompt: str,
    temperature: float | None,
    schema: dict[str, Any],
    extra_params: dict[str, Any] | None = None
) -> str:
    if provider == "openai":
        return call_openai(model, prompt, temperature, schema, extra_params)
    if provider == "anthropic":
        return call_anthropic(model, prompt, temperature, extra_params)
    if provider == "google":
        return call_google(model, prompt, temperature, schema, extra_params)
    raise ValueError(f"Unsupported provider: {provider}")


def call_with_retries(
    provider: str,
    model: str,
    prompt: str,
    temperature: float | None,
    *,
    require_explanation: bool,
    extra_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, str | None, int]:
    """Tagasta parsitud vastus, toorvastus, viimane viga ja katsete arv."""
    raw = ""
    last_error = None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            schema = SENTENCE_JSON_SCHEMA if require_explanation else PRESCRIPTIVISM_JSON_SCHEMA
            raw = call_model(provider, model, prompt, temperature, schema, extra_params)
            parsed = parse_and_validate_response(
                raw,
                require_explanation=require_explanation,
                provider=provider,
            )
            return parsed, raw, None, attempt
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if STOP_RUN_ON_QUOTA_ERROR and is_quota_error(exc):
                raise QuotaExhaustedError(last_error) from exc
            if attempt <= MAX_RETRIES:
                time.sleep(1.0 * attempt)
            else:
                return None, raw, last_error, attempt
    return None, raw, last_error, MAX_RETRIES + 1

# Katse käivitamine ja tulemuste salvestamine

@dataclass
class RunSpec:
    provider: str
    model: str
    list_label: str
    temperature_label: str
    temperature: float | None
    run_index: int
    seed: int
    extra_params: dict[str, Any] | None = None
    condition_label: str = ""


def run_sentence_trials(
    spec: RunSpec,
    trials: pd.DataFrame,
    task_prompt: str,
    format_prompt: str,
) -> list[dict[str, Any]]:
    rows = []
    for _, trial in trials.iterrows():
        prompt = build_sentence_prompt(trial["stimulus_text"], task_prompt, format_prompt)
        try:
            parsed, _raw, error, attempts = call_with_retries(
                spec.provider,
                spec.model,
                prompt,
                spec.temperature,
                require_explanation=True,
                extra_params=spec.extra_params,
            )
            stop_after_this_item = False
        except QuotaExhaustedError as exc:
            parsed, _raw, error, attempts = None, "", str(exc), 1
            stop_after_this_item = True
        now = datetime.now(timezone.utc).isoformat()
        base = {
            **{key: value for key, value in asdict(spec).items() if key != "condition_label"},
            "task": "sentence_acceptability",
            "timestamp_utc": now,
            "item_id": trial["item_id"],
            "phase": trial["phase"],
            "is_practice": bool(trial["is_practice"]),
            "presentation_order": int(trial["presentation_order"]),
            "stimulus_text": trial["stimulus_text"],
            "api_attempts": attempts,
            "error": error,
        }
        rating = parsed["hinnang"] if parsed else None
        explanation = parsed["pohjendus"] if parsed else None
        confidence = parsed["kindlus"] if parsed else None
        rows.append({**base, "rating": rating, "explanation": explanation, "confidence": confidence})
        if stop_after_this_item:
            print(f"Quota/rate limit reached; stopping sentence trials: {error}")
            break
        time.sleep(REQUEST_SLEEP_SECONDS)
    return rows


def run_prescriptivism_trials(
    spec: RunSpec,
    claims: list[dict[str, str]],
    prescriptivism_prompt: str,
) -> list[dict[str, Any]]:
    rows = []
    for order, claim in enumerate(claims, start=1):
        prompt = build_prescriptivism_prompt(claim["claim_text"], prescriptivism_prompt)
        try:
            parsed, _raw, error, attempts = call_with_retries(
                spec.provider,
                spec.model,
                prompt,
                spec.temperature,
                require_explanation=True,
                extra_params=spec.extra_params,
            )
            stop_after_this_item = False
        except QuotaExhaustedError as exc:
            parsed, _raw, error, attempts = None, "", str(exc), 1
            stop_after_this_item = True
        now = datetime.now(timezone.utc).isoformat()
        base = {
            **{key: value for key, value in asdict(spec).items() if key != "condition_label"},
            "task": "prescriptivism_claim",
            "timestamp_utc": now,
            "claim_id": claim["claim_id"],
            "presentation_order": order,
            "claim_text": claim["claim_text"],
            "api_attempts": attempts,
            "error": error,
        }
        rating = parsed["hinnang"] if parsed else None
        explanation = parsed["pohjendus"] if parsed else None
        confidence = parsed["kindlus"] if parsed else None
        rows.append({**base, "rating": rating, "explanation": explanation, "confidence": confidence})
        if stop_after_this_item:
            print(f"Quota/rate limit reached; stopping prescriptivism trials: {error}")
            break
        time.sleep(REQUEST_SLEEP_SECONDS)
    return rows


def output_paths(output_dir: Path, spec: RunSpec) -> tuple[Path, Path]:
    """Moodusta katse tingimustele vastavad kahe tulemuse faili nimed."""
    directory = output_dir / PROVIDER_FOLDERS[spec.provider]
    stub = f"{spec.condition_label}_run{spec.run_index}_{spec.list_label}"
    return (
        directory / f"{stub}_sentence_ratings.csv",
        directory / f"{stub}_prescriptivism_ratings.csv",
    )


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    # Ühtlusta puuduvate väärtuste ja tõeväärtuste esitus
    def format_value(value):
        if value is None:
            return "NA"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        return value
    # Režiim x välistab varasema katseandmestiku ülekirjutamise.
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=CSV_SEPARATOR, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: format_value(value) for key, value in row.items()} for row in rows)


def write_run_csvs(
    output_dir: Path,
    spec: RunSpec,
    sentence_rows: list[dict[str, Any]],
    prescr_rows: list[dict[str, Any]],
) -> None:
    sentence_path, prescr_path = output_paths(output_dir, spec)
    write_rows_csv(sentence_path, sentence_rows)
    write_rows_csv(prescr_path, prescr_rows)


def planned_run_specs() -> list[RunSpec]:
    """Koosta katsekordade loend, säilitades algse käivitamisjärjekorra."""
    specs = []
    for model_cfg in [m for m in MODELS if m.get("enabled", True)]:
        for list_label in LISTS_TO_RUN:
            for temp_cfg in conditions_for_model(model_cfg):
                for run_index in range(1, N_RUNS_PER_CELL + 1):
                    seed = make_seed(
                        model_cfg["model"],
                        list_label,
                        temp_cfg["temperature_label"],
                        run_index,
                    )
                    specs.append(RunSpec(
                        provider=model_cfg["provider"],
                        model=model_cfg["model"],
                        list_label=list_label,
                        temperature_label=temp_cfg["temperature_label"],
                        temperature=temp_cfg["temperature"],
                        run_index=run_index,
                        seed=seed,
                        extra_params=temp_cfg["extra_params"],
                        condition_label=temp_cfg["label"],
                    ))
    return specs


def check_output_paths(specs: list[RunSpec]) -> None:
    """Väldi kokkulangevaid failinimesid enne kulukaid API-päringuid."""
    paths = [path for spec in specs for path in output_paths(OUTPUT_DIR, spec)]
    if len(set(paths)) != len(paths):
        raise ValueError("Katse seaded annavad korduvad väljundfailide nimed.")
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Valitud katse väljundfailid on juba olemas. "
            "Varunda need või määra teine OUTPUT_DIR enne katse käivitamist. "
            f"Näiteks: {existing[0]}"
        )


def rows_contain_quota_error(rows: list[dict[str, Any]]) -> bool:
    return any(is_quota_error(RuntimeError(str(row.get("error", "")))) for row in rows)


def main() -> None:
    check_input_files()
    specs = planned_run_specs()
    check_output_paths(specs)
    task_prompt = read_text(TASK_PROMPT_FILE)
    format_prompt = read_text(FORMAT_PROMPT_FILE)
    prescriptivism_prompt = read_text(PRESCRIPTIVISM_PROMPT_FILE)
    claims = load_prescriptivism_claims(PRESCRIPTIVISM_FILE)
    source_dfs = {label: load_stimuli(STIMULUS_FILES[label]) for label in LISTS_TO_RUN}

    quota_blocked_models: set[tuple[str, str]] = set()
    for spec in specs:
        model_key = (spec.provider, spec.model)
        if model_key in quota_blocked_models:
            continue
        model_format_prompt = adapt_word_limit(format_prompt, spec.provider)
        model_prescriptivism_prompt = adapt_word_limit(prescriptivism_prompt, spec.provider)
        trials = ordered_trials(source_dfs[spec.list_label], spec.seed)
        print(
            f"Running {spec.provider}/{spec.model}, list {spec.list_label}, "
            f"{spec.condition_label}, run {spec.run_index}, seed {spec.seed}"
        )
        sentence_run_rows = run_sentence_trials(
            spec, trials, task_prompt, model_format_prompt
        )
        if rows_contain_quota_error(sentence_run_rows):
            prescr_run_rows = []
            quota_blocked_models.add(model_key)
            print(
                f"Skipping remaining calls for "
                f"{spec.provider}/{spec.model} due to quota/rate limit."
            )
        else:
            prescr_run_rows = run_prescriptivism_trials(
                spec, claims, model_prescriptivism_prompt
            )
            if rows_contain_quota_error(prescr_run_rows):
                quota_blocked_models.add(model_key)
                print(
                    f"Skipping remaining calls for "
                    f"{spec.provider}/{spec.model} due to quota/rate limit."
                )
        write_run_csvs(
            OUTPUT_DIR, spec, sentence_run_rows, prescr_run_rows
        )
        print(
            f"Wrote CSV outputs for {spec.provider}/{spec.model}, "
            f"list {spec.list_label}, {spec.condition_label}, run {spec.run_index}"
        )

    print(f"Done. Outputs written to: {OUTPUT_DIR.resolve()}")


def download_results() -> None:
    """Paki tulemuste kaust ZIP-faili ja laadi see Colabist alla."""
    import shutil
    from google.colab import files

    archive = shutil.make_archive(str(BASE_DIR / "LLM_valjund"), "zip", str(OUTPUT_DIR))
    files.download(archive)


# Skripti importimine ei tee API-päringuid. Käsureal kinnitab --run tegeliku katse.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eesti keele lausete vastuvõetavuse hindamise katse.")
    parser.add_argument("--run", action="store_true", help="Käivita katse ja tee tegelikud API-päringud.")
    args = parser.parse_args()
    preview_experiment_size()
    if args.run:
        main()
    else:
        print("Katse käivitamiseks lisa käsureale --run.")
