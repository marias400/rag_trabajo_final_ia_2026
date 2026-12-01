"""Respuestas verificables del historial y de los archivos del plan 2024."""
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CAREERS = {
    "ing_sistemas": ("Ingeniería en Sistemas de Información", "231"),
    "lic_sistemas": ("Licenciatura en Sistemas de Información", "235"),
    "ing_mecatronica": ("Ingeniería Mecatrónica", "233"),
}
ORDINALS = (
    r"primer[oa]?|1(?:er[oa]?|r[oa]?)?", r"segund[oa]|2(?:d[oa])?",
    r"tercer[oa]?|3(?:er[oa]?|r[oa]?)?", r"cuart[oa]|4(?:t[oa])?",
    r"quint[oa]|5(?:t[oa])?", r"sext[oa]|6(?:t[oa])?",
)


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if unicodedata.category(c) != "Mn")


def period(text, unit):
    unit_pattern = r"a(?:n|ni)o" if unit == "year" else r"(?:cuatrimestre|cuatri|semestre)"
    text = normalize(text)
    for number, ordinal in enumerate(ORDINALS, 1):
        if re.search(rf"\b(?:{ordinal})[.°ºª]*\s+{unit_pattern}\b|\b{unit_pattern}\s+(?:nro\.?\s*)?(?:{ordinal})\b", text):
            return number
    return None


def careers(text):
    q = normalize(text)
    engineering = bool(re.search(r"\b(?:ing(?:enieria)?\.?)\s+(?:en\s+)?(?:sistemas|sistmeas)\b", q))
    licenciatura = bool(re.search(r"\blic(?:enciatura)?\b", q))
    matches = []
    if engineering:
        matches.append("ing_sistemas")
    if licenciatura:
        matches.append("lic_sistemas")
    if "mecatronica" in q:
        matches.append("ing_mecatronica")
    if not matches and re.search(r"\b(?:sistemas|sistmeas)\b", q):
        matches.extend(("ing_sistemas", "lic_sistemas"))
    return matches


CAREER_PROMPT = "¿De qué carrera querés la información?"


def pending_question(history):
    # Cada aclaración se guarda como un turno completo. Si la respuesta
    # sigue siendo ambigua, conservar la solicitud inicial para el próximo turno.
    index = len(history) - 1
    pending = None
    while index >= 1 and history[index] == {"role": "assistant", "content": CAREER_PROMPT}:
        user = history[index - 1]
        if user["role"] != "user":
            break
        pending = user["content"]
        index -= 2
    return pending


@dataclass
class Answer:
    mode: str
    query: str
    text: str
    evidence: list


@lru_cache
def read_data(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def history_intent(text):
    q = normalize(text).strip(" ¿?!.")
    if re.fullmatch(r"(?:cual (?:fue|era|es) (?:mi|la) |recordame (?:mi|la) )primer[a]? (?:pregunta|consulta)(?: que (?:te )?hice)?", q):
        return "first"
    if re.fullmatch(r"(?:resumi(?:me|r)?|resume|dame un resumen de|hace(?:me)? un resumen de) (?:esta conversacion|la conversacion|el chat|este chat|lo (?:que )?hablado|lo que (?:hablamos|charlamos))(?: hasta (?:ahora|aca))?", q):
        return "summary"
    return None


def history_answer(intent, history):
    turns = []
    for msg in history:
        if msg["role"] == "user":
            turns.append([msg["content"], ""])
        elif msg["role"] == "assistant" and turns:
            turns[-1][1] = msg["content"]
    if not turns:
        return "Esta es tu primera consulta en esta sesión."
    if intent == "first":
        return f'Tu primera pregunta fue «{turns[0][0]}».'
    lines = []
    for question, answer in turns:
        # Extractos literales de las respuestas, manteniendo separados los roles.
        excerpt = " ".join(answer.split())
        if len(excerpt) > 260:
            excerpt = excerpt[:257].rsplit(" ", 1)[0] + "…"
        lines.append(f"- Preguntaste «{question}»." + (f" Respondí «{excerpt}»" if excerpt else ""))
    return "\n".join(lines)


def profile_evidence(career):
    number = CAREERS[career][1]
    active = False
    evidence = []
    for chunk in read_data("processed/chunks_pdfs.json"):
        if not chunk["source"].startswith(f"Ordenanza_CS_N_{number}_"):
            continue
        heading = chunk.get("heading", "")
        if re.search(r"\bperfil profesional\b", heading, re.I):
            active = True
        elif active and re.match(r"\d+[.\-]", heading):
            break
        if active and chunk["text"].lstrip().startswith("- "):
            text = chunk["text"].replace("vidą", "vida").replace("disciplińarios", "disciplinarios")
            evidence.append((text, {"source": chunk["source"], "page": chunk["page"]}, None))
    return evidence


def resolve(question, history, *, curriculum=True):
    intent = history_intent(question)
    if intent:
        return Answer("Historial de la sesión", question, history_answer(intent, history), [])
    if not curriculum:
        return None
    selected = []
    pending = pending_question(history)
    if pending:
        reply = normalize(question).strip(" ¿?.,!")
        if re.fullmatch(r"(?:(?:la|de|en|carrera|ingenieria|ing|licenciatura|lic|sistemas|informacion|mecatronica)\b[. ]*)+", reply):
            selected = careers(reply)
            if len(selected) != 1:
                return Answer("Aclaración de carrera", pending, CAREER_PROMPT, [])
            question = pending
    q = normalize(question)
    year, term = period(q, "year"), period(q, "term")
    profile = re.search(r"\bperfil (?:profesional|de (?:egreso|egrso|egresad[oa]))\b", q)
    listing = year and re.search(r"\b(?:materias|asignaturas)\b", q)
    # Solo resolver pedidos simples que el listado completo responde por sí solo.
    if not (listing or profile) or re.search(r"\b(?:y|o|excepto|solo|obligatorias|optativas|correlativas?|carga|horas|creditos|requisitos|compar\w*|aproba\w*|regular\w*|programacion|matematica|fisica|segun)\b", q):
        return None
    # Un modificador desconocido puede cambiar el conjunto pedido (p. ej. "optativas").
    # En ese caso dejar la consulta al pipeline general.
    common = set("que cual cuales como son es se las los el la en de del para plan 2024 unlar carrera tiene ingenieria ing licenciatura lic sistemas sistmeas informacion mecatronica".split())
    if listing:
        words = set("materias asignaturas hay cursan curso listame listar dame decime ano anio cuatrimestre cuatri semestre".split())
        tokens = [w for w in re.findall(r"\w+", q)
                  if not any(re.fullmatch(o, w) for o in ORDINALS)]
    else:
        words = set("perfil profesional egreso egrso egresado egresada".split())
        tokens = re.findall(r"\w+", q)
    if set(tokens) - (common | words):
        return None
    options = selected or careers(question)
    if len(options) != 1 and not (len(options) > 1 and " y " in q):
        for msg in reversed(history):
            if msg["role"] == "user":
                prior = careers(msg["content"])
                if prior:
                    options = [k for k in prior if not options or k in options]
                    break
    if len(options) != 1:
        return Answer("Aclaración de carrera", question, CAREER_PROMPT, [])
    key = options[0]
    name = CAREERS[key][0]
    if profile:
        evidence = profile_evidence(key)
        bullets = []
        for doc, meta, _ in evidence:
            for line in doc.splitlines():
                line = line.strip()
                if not line.startswith("- ") or len(line.split()) < 7:
                    continue
                # Evitar transcribir segmentos ilegibles del OCR.
                if not line[2:3].isupper() or re.search(r"(?:\b[a-z]{1,3}\s+){5,}", line.lower()) or not line.endswith("."):
                    continue
                bullets.append(line)
        if not bullets:
            return None
        pages = ", ".join(dict.fromkeys(str(m["page"]) for _, m, _ in evidence))
        return Answer("Sección Perfil Profesional", f"Perfil profesional de {name}",
                      f"Según el perfil profesional de {name}, entre las capacidades de egreso se encuentran:\n\n"
                      + "\n".join(bullets) + f"\n\nFuente: Ordenanza CS N° {CAREERS[key][1]}/23, sección 3.3, pág. {pages}.", evidence)
    plan = read_data(f"structured/correlatividades_{key}_2024.json")
    available_years = {a["anio"] for a in plan["asignaturas"]}
    if year not in available_years:
        years = ", ".join(str(n) for n in sorted(available_years))
        description = f"{name} · {plan['plan']}"
        source = plan.get("fuente_anio") or plan["fuente"]
        return Answer("Período fuera del plan", description,
                      f"El plan de {name} no incluye el {year}.º año. Los años disponibles son: {years}.\n\nFuente: {source}.",
                      [(description, {"source": source}, None)])
    rows = [a for a in plan["asignaturas"] if a["anio"] == year]
    when = f"{year}.º año" + (f", {term}.º cuatrimestre" if term else "")
    groups = {}
    for subject in rows:
        regime = subject["regimen"]
        if not term or regime.upper() in {f"{term}C", "A", "ANUAL"}:
            groups.setdefault(regime, []).append(subject["nombre"])
    result = "\n".join(f"- {regime}: {', '.join(names)}." for regime, names in groups.items())
    description = f"{name} · {plan['plan']} · {when}"
    source = plan.get("fuente_anio") or plan["fuente"]
    return Answer("Consulta al plan estructurado", description,
                  f"{description}\n\n{result or 'El plan no registra materias para ese período.'}\n\nFuente: {source}.",
                  [(description + "\n" + result, {"source":source}, None)])
