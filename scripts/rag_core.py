#!/usr/bin/env python3
"""
rag_core.py
------------
Lógica compartida del pipeline de consulta RAG (recuperación en ChromaDB +
llamadas a LMStudio), extraída para que la reutilicen tanto un script de
consola (05_rag_query.py) como cualquier app (ej. Streamlit) sin duplicar
código ni arreglar bugs en dos lugares distintos.

Qué vive acá:
- Carga cacheada del modelo de embeddings y del cliente de ChromaDB.
- retrieve_chunks(): recuperación semántica + forzado de chunk-resumen de año
  (la lógica que ya tenía 05_rag_query.py, sin cambios de comportamiento).
- call_lmstudio_chat(): llamada genérica al endpoint de chat de LMStudio,
  recibiendo una lista de mensajes ya armada (no un solo string), para poder
  mandar el historial real de la conversación como mensajes de chat.
- route_query(): el router conversacional. Antes de cada pregunta nueva,
  decide (a) si hace falta consultar la base para responder, y (b) si hace
  falta, reformula la pregunta como una consulta autocontenida (sin
  pronombres tipo "esa", "la anterior") para que el embedding tenga algo
  con qué buscar.
- build_rag_user_message(): arma el bloque de contexto + pregunta que se le
  manda al LLM como mensaje de usuario cuando sí hubo retrieval.

Nada de esto imprime en pantalla ni maneja argparse: eso queda en los
scripts que lo usan (05_rag_query.py, streamlit_app.py, etc).

Manejo de errores: call_lmstudio_chat() (y route_query(), que la usa
internamente) NUNCA llaman sys.exit() ni imprimen nada — levantan
LMStudioError con un mensaje ya listo para mostrarle al usuario. Un
sys.exit() acá tumbaría el proceso completo del servidor si esto corre
dentro de Streamlit, no solo la request actual, así que cada caller decide
qué hacer con la excepción (05_rag_query.py la imprime y corta con
sys.exit; streamlit_app.py la muestra con st.error y sigue vivo).
"""

import re
import sys
import curriculum_answers as curriculum

try:
    import chromadb
except ImportError:
    sys.exit("Falta chromadb. Instalalo con: pip install chromadb --break-system-packages")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("Falta sentence-transformers. Instalalo con: pip install sentence-transformers --break-system-packages")

try:
    import requests
except ImportError:
    sys.exit("Falta requests. Instalalo con: pip install requests --break-system-packages")


SYSTEM_PROMPT = (
    "Sos un asistente experto sobre los planes de estudios de las carreras de la UNLaR "
    "(Ingeniería en Sistemas, Licenciatura en Sistemas e Ingeniería Mecatrónica).\n"
    "Respondé las preguntas utilizando la información de los fragmentos de contexto "
    "provistos y el historial de la conversación.\n\n"
    "Ámbito de tus capacidades:\n"
    "- Podés responder sobre asignaturas de las 3 carreras, sus regímenes de cursado (anual, 1C, 2C) y el año de cursada.\n"
    "- Podés detallar las correlativas necesarias para cursar o rendir examen final.\n"
    "- Podés describir perfiles de egreso, incumbencias profesionales y estructuras curriculares según las ordenanzas.\n\n"
    "Instrucciones estrictas:\n"
    "1. Basate ÚNICAMENTE en la información de los fragmentos provistos para responder datos del plan de estudios.\n"
    "2. Si la respuesta está en los fragmentos, brindá la información completa y precisa (requisitos de cursado, examen final, año, etc.).\n"
    "3. Indicá la fuente de la información citando ÚNICAMENTE los fragmentos que aporten datos útiles (ej. 'Según el Fragmento 1...').\n"
    "4. NO menciones fragmentos que no contengan información relevante para la pregunta (ej. NO digas 'El Fragmento X no menciona esto' ni hagas un listado de fragmentos inútiles). Ignorá los fragmentos no relevantes en completo silencio.\n"
    "5. Si absolutamente ningún fragmento provisto contiene datos útiles para responder la pregunta, indicá brevemente que no disponés de esa información en los documentos del contexto.\n"
    "6. Respondé siempre en español, con un tono claro, directo y profesional."
)


ROUTER_SYSTEM_PROMPT = (
    "Sos el enrutador de un sistema RAG sobre los planes de estudios de las carreras de la UNLaR.\n"
    "Analizá el historial de conversación y la PREGUNTA NUEVA del usuario.\n\n"
    "Reglas de decisión:\n"
    "- RETRIEVAL: SI → Si la pregunta solicita información sobre asignaturas, correlativas, régimen, años, requisitos, perfil de egreso, incumbencias o cualquier dato del plan de estudios de la UNLaR.\n"
    "- RETRIEVAL: NO → Si es un saludo, agradecimiento, despedida, pide aclarar/resumir algo dicho previamente, o si es una PREGUNTA TOTALMENTE AJENA AL DOMINIO (ej. preguntas de cultura general, ocio, seguridad, instrucciones ilegales, o cosas que no pertenezcan al plan de estudios de la universidad).\n\n"
    "Si RETRIEVAL es SI, reformulá la pregunta como una consulta AUTOCONTENIDA y OPTIMIZADA para búsqueda semántica:\n"
    "1. Resolvé pronombres y referencias ambiguas usando el historial (ej. 'esa materia' → nombre real de la asignatura).\n"
    "2. Expandí siglas y abreviaturas del dominio (ej. 'BD' → 'Bases de Datos', 'SO' → 'Sistemas Operativos', 'POO' → 'Programación Orientada a Objetos', 'AM' → 'Análisis Matemático', 'FQ' → 'Física y Química').\n"
    "3. Si el contexto del historial permite inferir la carrera, mencionala explícitamente (ej. 'Ingeniería en Sistemas', 'Ingeniería Mecatrónica', 'Licenciatura en Sistemas').\n"
    "4. Eliminá muletillas y frases vacías que contaminen el embedding (ej. '¿Podés decirme...?' → pregunta directa).\n\n"
    "Elegí la ESTRATEGIA de búsqueda según estas reglas PRECISAS (en orden de prioridad):\n\n"
    "1. ESTRATEGIA: decompose\n"
    "   CUÁNDO: La pregunta menciona DOS O MÁS materias distintas, o pide datos de DISTINTOS tipos a la vez (ej. correlativas + régimen + año en una sola pregunta).\n"
    "   SEÑALES: conjunciones entre nombres de materias ('y', 'también', 'además'), listados, preguntas con múltiples signos de interrogación.\n"
    "   NO usar si la pregunta solo menciona una materia aunque sea larga.\n\n"
    "2. ESTRATEGIA: hyde\n"
    "   CUÁNDO: La pregunta es CONCEPTUAL, COMPARATIVA o NARRATIVA — no pregunta por datos puntuales sino por descripciones, objetivos, diferencias o características generales de carreras o del sistema educativo.\n"
    "   SEÑALES: palabras como 'perfil', 'egresado', 'incumbencias', 'enfoque', 'objetivo', 'diferencia entre', 'qué hace', 'qué estudia', 'cómo es', 'por qué', 'cuál es el propósito'.\n"
    "   TAMBIÉN usar si la pregunta habla de normativas generales, reglamentos o estructura curricular sin nombrar una materia específica.\n\n"
    "3. ESTRATEGIA: multi_query\n"
    "   CUÁNDO (cualquiera de estas condiciones):\n"
    "   a) La pregunta tiene MENOS DE 6 PALABRAS SIGNIFICATIVAS (sin artículos ni preposiciones).\n"
    "   b) Usa jerga informal, abreviaturas no estándar o términos ambiguos que pueden referirse a varias cosas (ej. 'proba', 'redes', 'sistemas', 'calculo', 'fisica').\n"
    "   c) La pregunta no nombra una materia exacta sino una TEMÁTICA AMPLIA (ej. 'materias de programación', 'asignaturas relacionadas con matemática', 'todo lo de segundo año').\n"
    "   d) La pregunta podría matchear con varios documentos distintos por ser genérica.\n\n"
    "4. ESTRATEGIA: direct\n"
    "   CUÁNDO: La pregunta nombra UNA materia específica con su nombre completo o casi completo Y pregunta por UN solo dato concreto (correlativas, año, régimen, código). SOLO si no aplica ninguna de las estrategias anteriores.\n\n"
    "REGLA DE DESEMPATE: ante la duda entre direct y multi_query, elegí multi_query. Es mejor generar variantes de más que de menos.\n\n"
    "Formato de respuesta OBLIGATORIO (no agregues introducciones ni explicaciones):\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: <pregunta reformulada>\n"
    "ESTRATEGIA: <direct|decompose|multi_query|hyde>\n"
    "RAZON: <una frase corta explicando por qué elegiste esa estrategia>\n\n"
    "O bien:\n"
    "RETRIEVAL: NO\n"
    "PREGUNTA: (no aplica)\n"
    "ESTRATEGIA: direct\n"
    "RAZON: no necesita buscar\n\n"
    "EJEMPLOS:\n\n"
    "PREGUNTA NUEVA: ¿Cómo robar un banco?\n"
    "RETRIEVAL: NO\n"
    "PREGUNTA: (no aplica)\n"
    "ESTRATEGIA: direct\n"
    "RAZON: pregunta totalmente ajena al dominio y planes de estudios de la universidad\n\n"
    "PREGUNTA NUEVA: ¿Qué correlativas tiene Cálculo Numérico?\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: correlativas de Cálculo Numérico Ingeniería en Sistemas UNLaR\n"
    "ESTRATEGIA: direct\n"
    "RAZON: pregunta sobre una sola materia y un solo dato concreto\n\n"
    "PREGUNTA NUEVA: bd\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: Bases de Datos\n"
    "ESTRATEGIA: multi_query\n"
    "RAZON: consulta de una sola palabra ambigua, menos de 6 palabras significativas\n\n"
    "PREGUNTA NUEVA: materias de programación sistemas\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: asignaturas de programación en Ingeniería en Sistemas UNLaR\n"
    "ESTRATEGIA: multi_query\n"
    "RAZON: temática amplia sin materia específica, podría matchear con muchos documentos\n\n"
    "PREGUNTA NUEVA: proba\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: Probabilidad y Estadística\n"
    "ESTRATEGIA: multi_query\n"
    "RAZON: jerga informal extremadamente corta, alta ambigüedad\n\n"
    "PREGUNTA NUEVA: ¿Qué correlativas tienen Análisis Matemático II y Cálculo Numérico?\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: correlativas de Análisis Matemático II y Cálculo Numérico Ingeniería en Sistemas\n"
    "ESTRATEGIA: decompose\n"
    "RAZON: pregunta sobre dos materias distintas a la vez\n\n"
    "PREGUNTA NUEVA: dame las correlativas, el año y el régimen de Física I\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: correlativas año régimen de cursado de Física I Ingeniería en Sistemas\n"
    "ESTRATEGIA: decompose\n"
    "RAZON: pide tres tipos de datos distintos sobre la misma materia\n\n"
    "PREGUNTA NUEVA: ¿Cuál es el perfil de egreso de Ingeniería Mecatrónica?\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: perfil profesional de los egresados de Ingeniería Mecatrónica UNLaR\n"
    "ESTRATEGIA: hyde\n"
    "RAZON: pregunta conceptual/narrativa sobre características generales de la carrera\n\n"
    "PREGUNTA NUEVA: ¿Qué diferencia hay entre Ingeniería en Sistemas y Licenciatura en Sistemas?\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: diferencias entre Ingeniería en Sistemas y Licenciatura en Sistemas UNLaR\n"
    "ESTRATEGIA: hyde\n"
    "RAZON: pregunta comparativa y conceptual entre dos carreras\n\n"
    "PREGUNTA NUEVA: ¿Cómo es el plan de estudios de mecatrónica?\n"
    "RETRIEVAL: SI\n"
    "PREGUNTA: estructura curricular plan de estudios Ingeniería Mecatrónica UNLaR\n"
    "ESTRATEGIA: hyde\n"
    "RAZON: pregunta narrativa sobre la estructura general de la carrera, sin materia específica"
)



class LMStudioError(Exception):
    """Error al hablar con LMStudio (conexión, timeout, o HTTP).
    El mensaje ya viene formateado y listo para mostrarle al usuario tal
    cual (por consola o en la UI de Streamlit)."""
    pass


ORDINAL_ANIO = {
    "primer": 1, "1er": 1, "1ro": 1,
    "segundo": 2, "2do": 2,
    "tercer": 3, "tercero": 3, "3er": 3,
    "cuarto": 4, "4to": 4,
    "quinto": 5, "5to": 5,
}

# Caches simples en memoria de proceso: evitan recargar el modelo de
# embeddings o reabrir el cliente de Chroma en cada pregunta de una sesión
# de chat (antes cada llamada a retrieve_chunks() hacía SentenceTransformer(...)
# desde cero, lo cual es carísimo si se repite muchas veces por conversación).
_model_cache: dict[str, "SentenceTransformer"] = {}
_client_cache: dict[str, "chromadb.PersistentClient"] = {}
_bm25_cache: dict[str, tuple] = {}
_reranker_cache: dict[str, "CrossEncoder"] = {}


def get_embedding_model(model_name: str) -> "SentenceTransformer":
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def get_chroma_collection(db_path: str, collection_name: str):
    if db_path not in _client_cache:
        _client_cache[db_path] = chromadb.PersistentClient(path=db_path)
    client = _client_cache[db_path]
    return client.get_collection(collection_name)


def get_bm25_index(db_path: str, collection_name: str):
    key = f"{db_path}_{collection_name}"
    if key not in _bm25_cache:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            sys.exit("Falta rank-bm25. Instalalo con: pip install rank-bm25")
        
        collection = get_chroma_collection(db_path, collection_name)
        data = collection.get()
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        
        # Tokenización simple para BM25
        tokenized_corpus = [re.findall(r"\w+", str(doc).lower()) for doc in docs]
        bm25 = BM25Okapi(tokenized_corpus)
        _bm25_cache[key] = (bm25, docs, metas)
    return _bm25_cache[key]


def get_reranker(model_name: str):
    if model_name not in _reranker_cache:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            sys.exit("Falta sentence-transformers. Instalalo con: pip install sentence-transformers")
        print(f"Cargando modelo reranker '{model_name}'...")
        # En macOS, evitar que el reranker compita con el LLM por memoria MPS.
        device = "cpu" if sys.platform == "darwin" else None
        _reranker_cache[model_name] = CrossEncoder(model_name, device=device)
    return _reranker_cache[model_name]


def _predict_reranker(model_name: str, pairs: list[list[str]]):
    reranker = get_reranker(model_name)
    if sys.platform == "darwin":
        return reranker.predict(pairs, batch_size=1)
    return reranker.predict(pairs)


def detect_anio_query(query: str) -> int | None:
    """
    Si la pregunta menciona explícitamente un año de la carrera (ej. "primer año",
    "2do año", "año 3"), devuelve el número de año (1-5). Si no, devuelve None.
    """
    return curriculum.period(query, "year")



_ASIGNATURAS_CACHE = None


def _normalize_text(text: str) -> str:
    import unicodedata
    text = text.lower()
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def _load_asignaturas_map():
    global _ASIGNATURAS_CACHE
    if _ASIGNATURAS_CACHE is not None:
        return _ASIGNATURAS_CACHE
    
    import json
    from pathlib import Path
    dir_path = Path(__file__).parent.parent / "data" / "structured"
    _ASIGNATURAS_CACHE = []
    if dir_path.is_dir():
        for path in sorted(dir_path.glob("correlatividades_*.json")):
            try:
                stem = path.stem
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                    for asig in data.get("asignaturas", []):
                        _ASIGNATURAS_CACHE.append({
                            "n": asig["n"],
                            "nombre": asig["nombre"],
                            "norm": _normalize_text(asig["nombre"]),
                            "stem": stem,
                        })
            except Exception:
                pass
    _ASIGNATURAS_CACHE.sort(key=lambda x: len(x["norm"]), reverse=True)
    return _ASIGNATURAS_CACHE


ROMAN_TO_INT = {
    "i": 1, "1": 1,
    "ii": 2, "2": 2,
    "iii": 3, "3": 3,
    "iv": 4, "4": 4,
    "v": 5, "5": 5,
    "vi": 6, "6": 6,
}


def _extract_base_name_and_roman(norm_name: str) -> tuple[str, int | None]:
    m = re.search(r"\s+(iii|ii|i|iv|v|vi|\d)$", norm_name)
    if m:
        roman_str = m.group(1)
        base = norm_name[:m.start()].strip()
        num = ROMAN_TO_INT.get(roman_str)
        return base, num
    return norm_name.strip(), None


def detect_asignaturas_query(query: str) -> list[tuple[str, int]]:
    """
    Detecta todas las asignaturas del plan mencionadas en la consulta (ej. 'bases de datos' -> [('correlatividades_ing_sistemas_2024', 25), ...]).
    Maneja plurales y números romanos/arábigos.
    Devuelve lista de tuplas (stem, n) de asignaturas.
    """
    q_norm = _normalize_text(query)
    q_norm = re.sub(r"\bbases\b", "base", q_norm)
    q_norm = re.sub(r"\balgoritmos\b", "algoritmo", q_norm)
    q_norm = re.sub(r"\bredes\b", "red", q_norm)
    q_norm = re.sub(r"\bsistemas\b", "sistema", q_norm)

    asignaturas = _load_asignaturas_map()
    
    base_map = {}
    for asig in asignaturas:
        norm_name = asig["norm"]
        norm_name = re.sub(r"\bbases\b", "base", norm_name)
        norm_name = re.sub(r"\balgoritmos\b", "algoritmo", norm_name)
        norm_name = re.sub(r"\bredes\b", "red", norm_name)
        norm_name = re.sub(r"\bsistemas\b", "sistema", norm_name)
        
        base, num = _extract_base_name_and_roman(norm_name)
        base_map.setdefault(base, []).append((num, asig["stem"], asig["n"]))

    matched = []
    
    for base, num_list in base_map.items():
        pattern = rf"\b{re.escape(base)}\b"
        found = bool(re.search(pattern, q_norm))
            
        if found:
            m_num = re.search(re.escape(base) + r"\s+(iii|ii|i|iv|v|vi|\d)\b", q_norm)
            if m_num:
                req_num = ROMAN_TO_INT.get(m_num.group(1))
                for num, stem, asig_n in num_list:
                    if num == req_num:
                        matched.append((stem, asig_n))
            else:
                for num, stem, asig_n in num_list:
                    matched.append((stem, asig_n))

    res = []
    for item in matched:
        if item not in res:
            res.append(item)
    return res


def detect_career_stems(query: str) -> list[str]:
    """Detects which career(s) the query refers to and returns matching stem prefixes.
    Returns a list of stem strings (e.g., "correlatividades_ing_sistemas_2024")
    or empty list if none detected.
    """
    return [f"correlatividades_{key}_2024" for key in curriculum.careers(query)]


NO_EVIDENCE_MESSAGE = "No encontré evidencia suficiente en los documentos del plan de estudios para responder esa consulta."

_RETRIEVAL_COMMON_TERMS = set(
    "cual cuales como cuanto donde quienes para porque sobre tiene tienen hace "
    "dime decime puedo quiero saber informacion necesito consulta pregunta "
    "hablame explica indicar indica ingenieria licenciatura carreras sistemas "
    "mecatronica unlar universidad nacional rioja existe existen materia materias".split()
)


def _retrieval_terms(text):
    return {
        word.rstrip("s")
        for word in re.findall(r"\b[a-z]{4,}\b", _normalize_text(text))
        if word not in _RETRIEVAL_COMMON_TERMS
    }


def _unsupported_retrieval_question(question):
    normalized = _normalize_text(question)
    words = re.findall(r"\b[a-z]+\b", normalized)
    if not words or all(re.search(r"[bcdfghjklmnpqrstvwxz]{4}|^[bcdfghjklmnpqrstvwxz]+$", word) for word in words):
        return True
    # Estos formatos piden las correlativas de una asignatura concreta.
    explicit_subject = re.search(
        r"\b(?:correlativas?|prerrequisitos?)\s+(?:tiene\s+|de\s+)(?!la\s+carrera\b|el\s+plan\b|las\s+materias\b|(?:ingenieria|ing|licenciatura|lic)\b)",
        normalized,
    )
    return bool(
        explicit_subject
        and not curriculum.period(question, "year")
        and not re.search(r"\b(?:plan de estudios|para cursar|para rendir|en general)\s*[?!.]*$", normalized)
        and not detect_asignaturas_query(question)
        and not _variant_details(question)[1]
    )


def retrieval_clarification(query, *, career_scope=None):
    career_keys = curriculum.careers(query) if career_scope is None else career_scope
    if len(career_keys) == 1:
        return None
    normalized = _normalize_text(query)
    if len(career_keys) > 1 and sum(bool(re.search(pattern, normalized)) for pattern in (
        r"\b(?:ing|ingenieria)\.?\s+(?:en\s+)?sistemas\b",
        r"\blic(?:enciatura)?\b",
        r"\bmecatronica\b",
    )) > 1:
        return None

    matching_stems = {stem for stem, _ in detect_asignaturas_query(query)}
    if career_keys:
        matching_stems.intersection_update(f"correlatividades_{key}_2024" for key in career_keys)
    if len(matching_stems) > 1:
        return curriculum.CAREER_PROMPT
    return None


def prepare_retrieval_question(question, history):
    """Completa la carrera a partir de una aclaración o devuelve un mensaje inmediato."""
    pending = curriculum.pending_question(history)
    reply = _normalize_text(question).strip(" ¿?.,!")
    if pending and re.fullmatch(
        r"(?:(?:la|de|en|carrera|ingenieria|ing|licenciatura|lic|sistemas|informacion|mecatronica)\b[. ]*)+",
        reply,
    ):
        careers = curriculum.careers(reply)
        if len(careers) == 1:
            career = careers[0]
            pending_careers = curriculum.careers(pending)
            subject_stems = {stem for stem, _ in detect_asignaturas_query(pending)}
            if ((pending_careers and career not in pending_careers)
                    or (subject_stems and f"correlatividades_{career}_2024" not in subject_stems)):
                return question, curriculum.CAREER_PROMPT
            return f"{pending} ({curriculum.CAREERS[career][0]})", None
        return question, curriculum.CAREER_PROMPT

    if not _is_simple_chitchat(question) and _unsupported_retrieval_question(question):
        return question, NO_EVIDENCE_MESSAGE
    clarification = retrieval_clarification(question)
    if clarification:
        subject_stems = {stem for stem, _ in detect_asignaturas_query(question)}
        current_careers = curriculum.careers(question)
        for msg in reversed(history):
            if msg["role"] != "user":
                continue
            prior = curriculum.careers(msg["content"])
            if prior:
                if len(prior) == 1 and (not current_careers or prior[0] in current_careers):
                    if f"correlatividades_{prior[0]}_2024" in subject_stems:
                        return f"{question} ({curriculum.CAREERS[prior[0]][0]})", None
                break
    return question, clarification


def _is_bundled_collection(db_path, collection_name):
    from pathlib import Path
    return collection_name == "curriculum" and Path(db_path).resolve() == Path(__file__).resolve().parents[1] / "chroma_db"


def retrieve_chunks(
    query: str,
    db_path: str,
    collection_name: str,
    model_name: str,
    n_results: int,
    use_hybrid: bool = False,
    reranker_model: str = None,
    debug_data: dict = None,
    career_scope: list | None = None,
):
    """Recupera los n_results chunks más relevantes para query, forzando
    además el chunk estructurado de asignatura o de año si la pregunta los menciona.
    Soporta búsqueda híbrida (BM25 + Semántica + RRF) y reranking con CrossEncoder.

    Si se pasa `debug_data` (dict vacío), lo rellena con telemetría de cada paso.
    """
    career_keys = curriculum.careers(query) if career_scope is None else career_scope
    sources = set()
    bundled = _is_bundled_collection(db_path, collection_name)
    if bundled and (_unsupported_retrieval_question(query) or retrieval_clarification(query, career_scope=career_keys)):
        return []
    collection = get_chroma_collection(db_path, collection_name)
    if career_keys and bundled:
        for key in career_keys:
            plan = curriculum.read_data(f"structured/correlatividades_{key}_2024.json")
            sources.update((plan["fuente"], plan["fuente_anio"]))
        # Chroma filtra por igualdad de metadatos. Incluir tanto los PDF como
        # las ordenanzas citadas por las correlativas y los resúmenes anuales.
        for chunk in curriculum.read_data("processed/chunks_pdfs.json"):
            source = chunk["source"]
            for key in career_keys:
                number = int(curriculum.CAREERS[key][1])
                if re.search(rf"(?:_N_{number}_|_N_{number + 1}_|_OCS_{number + 1}-)", source):
                    sources.add(source)
    where_filter = {"source": {"$in": sorted(sources)}} if sources else None

    if not use_hybrid:
        model = get_embedding_model(model_name)
        query_embedding = model.encode([query]).tolist()
        candidate_count = max(n_results, 30) if bundled else n_results
        results = collection.query(query_embeddings=query_embedding, n_results=candidate_count, where=where_filter)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        retrieved = list(zip(docs[:n_results], metas[:n_results], distances[:n_results]))

        semantic_docs = docs
        if debug_data is not None:
            debug_data["mode"] = "solo_semantica"
            debug_data["semantica"] = {
                "n_candidatos": len(docs),
                "top_distancias": [round(d, 4) for d in distances[:5]],
            }
    else:
        # 1. Búsqueda Semántica
        k_candidates = max(n_results * 3, 30)
        model = get_embedding_model(model_name)
        query_embedding = model.encode([query]).tolist()
        sem_results = collection.query(query_embeddings=query_embedding, n_results=k_candidates, where=where_filter)

        sem_docs = sem_results["documents"][0]
        semantic_docs = sem_docs
        sem_metas = sem_results["metadatas"][0]
        sem_distances = sem_results["distances"][0]

        if debug_data is not None:
            debug_data["mode"] = "hibrida"
            debug_data["semantica"] = {
                "n_candidatos": len(sem_docs),
                "top_distancias": [round(d, 4) for d in sem_distances[:5]],
                "top_fuentes": [
                    sem_metas[i].get("source", "?") for i in range(min(5, len(sem_metas)))
                ],
            }

        # 2. Búsqueda Léxica (BM25)
        bm25, bm25_docs, bm25_metas = get_bm25_index(db_path, collection_name)
        tokenized_query = re.findall(r"\w+", query.lower())
        bm25_scores = bm25.get_scores(tokenized_query)

        # Aplicar el mismo filtro de carrera sobre los scores de BM25
        filtered_bm25_scores = []
        for idx, (doc, meta) in enumerate(zip(bm25_docs, bm25_metas)):
            score = bm25_scores[idx]
            # Si hay un filtro activo, verificar si el documento coincide con alguna de las palabras clave de carrera
            if sources and meta.get("source") not in sources:
                score = -9999.0
            filtered_bm25_scores.append(score)

        # Obtener los top k_candidates índices de BM25 filtrados
        top_bm25_idx = sorted(range(len(filtered_bm25_scores)), key=lambda i: filtered_bm25_scores[i], reverse=True)[:k_candidates]
        # Excluir candidatos sin señal léxica positiva.
        top_bm25_idx = [i for i in top_bm25_idx if filtered_bm25_scores[i] > 0]

        if debug_data is not None:
            debug_data["bm25"] = {
                "tokens_query": tokenized_query,
                "top_scores": [
                    {"score": round(bm25_scores[i], 4), "fuente": bm25_metas[i].get("source", "?")}
                    for i in top_bm25_idx[:5]
                ],
            }

        # 3. Fusión RRF (Reciprocal Rank Fusion)
        rrf_scores = {}

        for rank, (doc, meta) in enumerate(zip(sem_docs, sem_metas)):
            if doc not in rrf_scores:
                rrf_scores[doc] = {"meta": meta, "score": 0.0}
            rrf_scores[doc]["score"] += 1.0 / (60 + rank + 1)

        for rank, idx in enumerate(top_bm25_idx):
            doc = bm25_docs[idx]
            meta = bm25_metas[idx]
            if doc not in rrf_scores:
                rrf_scores[doc] = {"meta": meta, "score": 0.0}
            rrf_scores[doc]["score"] += 1.0 / (60 + rank + 1)

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1]["score"], reverse=True)
        retrieved = [(doc, data["meta"], data["score"]) for doc, data in sorted_rrf[:n_results]]

        if debug_data is not None:
            debug_data["rrf"] = {
                "n_docs_fusionados": len(sorted_rrf),
                "top_resultados": [
                    {"score_rrf": round(data["score"], 6), "fuente": data["meta"].get("source", "?")}
                    for _doc, data in sorted_rrf[:5]
                ],
            }

    forced_ids = []
    # Detect asignaturas and add their specific correlativa IDs
    asig_ids = detect_asignaturas_query(query)
    scope = [f"correlatividades_{key}_2024" for key in career_keys]
    for stem, asig_n in asig_ids:
        if scope and stem not in scope:
            continue
        forced_ids.append(f"{stem}_correlativa_{asig_n:02d}")

    # Detect year and add year summary IDs for all stems (or limited to career stems)
    anio = detect_anio_query(query)
    if anio is not None:
        career_stems = scope
        if career_stems:
            stems_to_use = career_stems
        else:
            stems_to_use = set(asig["stem"] for asig in _load_asignaturas_map())
        for stem in stems_to_use:
            forced_ids.append(f"{stem}_anio_{anio:02d}")

    if debug_data is not None:
        debug_data["forced_ids"] = forced_ids if forced_ids else []

    if bundled and not forced_ids:
        terms = _retrieval_terms(query)
        if not any(terms & _retrieval_terms(doc) for doc in semantic_docs):
            return []

    # Retrieve forced chunks, prioritize them
    for chunk_id in forced_ids:
        try:
            forced = collection.get(ids=[chunk_id])
        except Exception:
            forced = None
        if forced and forced.get("ids"):
            forced_doc = forced["documents"][0]
            forced_meta = forced["metadatas"][0]
            already_present = any(doc == forced_doc for doc, _meta, _dist in retrieved)
            if already_present:
                retrieved = [(forced_doc, forced_meta, None)] + [
                    r for r in retrieved if r[0] != forced_doc
                ]
            else:
                retrieved = [(forced_doc, forced_meta, None)] + retrieved[: max(len(retrieved) - 1, 0)]

    # 4. Reranking (opcional)
    if reranker_model and retrieved:
        pairs = [[query, doc] for doc, meta, dist in retrieved]
        scores = _predict_reranker(reranker_model, pairs)

        scored_retrieved = list(zip(retrieved, scores))
        scored_retrieved.sort(key=lambda x: x[1], reverse=True)

        if debug_data is not None:
            debug_data["reranking"] = [
                {
                    "rank": i + 1,
                    "score_reranker": round(float(s), 4),
                    "fuente": item[0][1].get("source", "?"),
                    "texto_preview": item[0][0][:80].replace("\n", " "),
                }
                for i, (item, s) in enumerate(sorted(
                    zip(scored_retrieved, [x[1] for x in scored_retrieved]),
                    key=lambda x: x[1], reverse=True
                )[:5])
            ]

        retrieved = [(item[0][0], item[0][1], float(item[1])) for item in scored_retrieved]

    return retrieved


def retrieve_with_multi_query(
    queries: list,
    db_path: str,
    collection_name: str,
    model_name: str,
    n_results: int,
    use_hybrid: bool = False,
    reranker_model: str = None,
    debug_data: dict = None,
) -> list:
    """Fusiona los resultados de múltiples queries usando Reciprocal Rank Fusion (RRF).

    La primera query de la lista recibe mayor peso (1.5x), asumiendo que es la
    pregunta original o la principal. Las demás son variantes o sub-preguntas.
    Si se pasa un reranker, se aplica al final usando la primera query.
    Si se pasa `debug_data` (dict vacío), lo rellena con telemetría de cada paso.
    """
    all_docs: dict = {}  # doc_text -> {meta, score}
    per_query_counts = []

    primary_scope = curriculum.careers(queries[0]) if queries else []
    for q_idx, query in enumerate(queries):
        weight = 1.5 if q_idx == 0 else 1.0
        results = retrieve_chunks(
            query, db_path, collection_name, model_name, n_results,
            use_hybrid=use_hybrid, reranker_model=None, career_scope=primary_scope or None
        )
        if q_idx == 0 and not results and _is_bundled_collection(db_path, collection_name):
            return []
        per_query_counts.append({"query": query[:80], "n_resultados": len(results), "peso": weight})
        for rank, (doc, meta, _dist) in enumerate(results):
            if doc not in all_docs:
                all_docs[doc] = {"meta": meta, "score": 0.0}
            all_docs[doc]["score"] += weight / (60 + rank + 1)

    sorted_docs = sorted(all_docs.items(), key=lambda x: x[1]["score"], reverse=True)
    retrieved = [(doc, data["meta"], data["score"]) for doc, data in sorted_docs[:n_results]]

    if debug_data is not None:
        debug_data["multi_query_rrf"] = {
            "n_queries": len(queries),
            "per_query": per_query_counts,
            "n_docs_fusionados": len(sorted_docs),
            "top_resultados": [
                {"score_rrf": round(data["score"], 6), "fuente": data["meta"].get("source", "?")}
                for _doc, data in sorted_docs[:5]
            ],
        }

    # Reranking unificado al final con la primera query (la original)
    if reranker_model and retrieved:
        pairs = [[queries[0], doc] for doc, _meta, _dist in retrieved]
        scores = _predict_reranker(reranker_model, pairs)
        scored = list(zip(retrieved, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        if debug_data is not None:
            debug_data["reranking"] = [
                {
                    "rank": i + 1,
                    "score_reranker": round(float(s), 4),
                    "fuente": item[1].get("source", "?"),
                    "texto_preview": item[0][:80].replace("\n", " "),
                }
                for i, (item, s) in enumerate(scored[:5])
            ]

        retrieved = [(item[0][0], item[0][1], float(item[1])) for item in scored]

    return retrieved


def generate_multi_queries(
    question: str,
    base_url: str,
    model: str,
    timeout: int,
    n_queries: int = 5,
    api_key: str = None,
) -> list:
    """Genera hasta `n_queries` preguntas alternativas para cubrir distintos
    ángulos de búsqueda sobre el mismo tema."""
    prompt = (
        f"Generá {n_queries} formas diferentes de preguntar lo mismo sobre planes de estudios de la UNLaR.\n"
        "Cada variación debe buscar EXACTAMENTE la misma información pero con distintas palabras.\n"
        "NO cambies el tema. NO agregues preguntas sobre cosas que no se preguntan en la original.\n"
        "Devolvé SOLO las preguntas, una por línea, sin numeración ni explicaciones.\n\n"
        "EJEMPLO:\n"
        "PREGUNTA ORIGINAL: ¿Qué correlativas tiene Cálculo Numérico en Ing. en Sistemas?\n"
        "VARIACIONES:\n"
        "¿Cuáles son las materias previas de Cálculo Numérico en Ingeniería en Sistemas?\n"
        "¿Qué materias necesito tener aprobadas o regulares para cursar Cálculo Numérico?\n"
        "requisitos y correlatividades de Cálculo Numérico ingeniería sistemas\n"
        "materias correlativas para rendir Cálculo Numérico ingeniería sistemas UNLaR\n"
        "¿Qué asignaturas son prerequisito de Cálculo Numérico en el plan de estudios?\n\n"
        f"PREGUNTA ORIGINAL: {question}\n\nVARIACIONES:"
    )
    messages = [
        {"role": "system", "content": "Generás variaciones de preguntas para mejorar la búsqueda en documentos académicos universitarios."},
        {"role": "user", "content": prompt},
    ]
    raw = call_lmstudio_chat(
        messages, base_url=base_url, model=model,
        temperature=0.6, timeout=timeout, max_tokens=350, api_key=api_key
    )
    queries = []
    for line in raw.strip().splitlines():
        line = re.sub(r"^[\d]+[.)\-]\s*|^[-•*]\s*", "", line.strip()).strip()
        if len(line) > 10 and line not in queries and _compatible_variant(question, line):
            queries.append(line)
    return queries[:n_queries]



def generate_hyde_attempt(
    question: str,
    base_url: str,
    model: str,
    timeout: int,
    api_key: str = None,
) -> tuple[str, str | None]:
    """Devuelve el borrador y el motivo de descarte, si corresponde."""
    prompt = (
        "Escribí un párrafo que responda directamente la consulta como si fuera un fragmento "
        "de un plan de estudios de la UNLaR. Es una respuesta hipotética para buscar documentos. "
        "Incluí contenido concreto y vocabulario relacionado con lo preguntado. "
        "Respetá la carrera, materia, año y cuatrimestre mencionados. "
        "No recomiendes buscar información, no expliques el procedimiento y no repitas la pregunta.\n"
        f"Consulta: {question}\nRespuesta hipotética:"
    )
    messages = [
        {"role": "system", "content": "Generás fragmentos de texto estilo ordenanza universitaria sobre planes de estudios."},
        {"role": "user", "content": prompt},
    ]
    draft = call_lmstudio_chat(
        messages, base_url=base_url, model=model,
        temperature=0.3, timeout=timeout, max_tokens=250, api_key=api_key
    ).strip()
    # El documento hipotético puede proponer datos nuevos, pero no cambiar
    # la carrera ni el período solicitado. Nunca se usa como fuente final.
    if not draft:
        return "", "El modelo devolvió un texto vacío."
    if "?" in draft or re.search(
        r"\b(?:se puede consultar|es recomendable buscar|consultar el plan|buscar informacion)\b",
        _normalize_text(draft),
    ):
        return draft, "El texto no formula una respuesta hipotética directa."
    if not _compatible_variant(question, draft, hypothetical=True):
        return draft, "El texto se aparta de los datos o el tema de la consulta."
    return draft, None



def generate_hyde_document(
    question: str,
    base_url: str,
    model: str,
    timeout: int,
    api_key: str = None,
) -> str:
    """Devuelve solo un documento hipotético apto para la búsqueda."""
    draft, reason = generate_hyde_attempt(question, base_url, model, timeout, api_key)
    return "" if reason else draft


def _independent_parts(question):
    """Una conjunción entre filtros del mismo listado no constituye dos pedidos."""
    q = _normalize_text(question)
    if curriculum.history_intent(question):
        return False
    if not re.search(r"\b(?:y|ademas|tambien)\b|[,;]|\?.+\?", q):
        return False
    names = {row["norm"] for row in _load_asignaturas_map()
             if re.search(r"\b" + re.escape(row["norm"]) + r"\b", q)}
    # Física I y Física II son dos materias; Física I sola no cuenta como Física.
    names = {n for n in names if not any(m.startswith(n + " ") for m in names if m != n)}
    topics = sum(bool(re.search(pattern, q)) for pattern in (
        r"correlativ|prerrequisit", r"regimen|modalidad", r"carga horaria|horas",
        r"creditos", r"perfil", r"alcances|incumbencias", r"\bobjetivos?\b",
        r"\b(?:en que|el|su) a[nñ]o\b",
    ))
    return len(names) >= 2 or topics >= 2 or bool(re.search(r"\?.+\?", q))


_VARIANT_TOPICS = {
    "correlativas": r"\b(?:correlativ\w*|pre[\s-]?r?requisit\w*|(?:materias|asignaturas) (?:previas|requeridas)|(?:requisitos|condiciones) para (?:cursar|rendir)|(?:necesito|debo|hay que) (?:tener |haber )?(?:aprobar|aprobad\w*|regulariz\w*))\b",
    "regimen": r"\b(?:regimen|modalidad|presencialidad)\b",
    "horas": r"\b(?:carga horaria|horas)\b",
    "creditos": r"\bcreditos?\b",
    "perfil": r"\b(?:perfil|egresad\w*|egr[es]*so|competencias profesionales)\b",
    "alcances": r"\b(?:alcances?|incumbencias?)\b",
    "objetivos": r"\b(?:objetivos?|proposito)\b",
    "codigo": r"\bcodigos?\b",
    "duracion": r"\b(?:duracion|cuanto dura)\b",
    "comparacion": r"\b(?:diferencias?|compar\w*|similitudes?)\b",
    "anio": r"\b(?:en que|el|su) a[nñ]o\b",
}


def _variant_details(text):
    normalized = _normalize_text(text)
    aliases = {
        "bd|bases de datos": "base de datos",
        "poo": "programacion orientada a objetos",
        "so": "sistemas operativos",
        "am": "analisis matematico",
        "fq": "fisica y quimica",
        "proba": "probabilidad y estadistica",
    }
    for pattern, name in aliases.items():
        normalized = re.sub(rf"\b(?:{pattern})\b", name, normalized)

    subjects = set()
    for row in _load_asignaturas_map():
        name = row["norm"]
        base, level = _extract_base_name_and_roman(name)
        if level is None:
            normalized, count = re.subn(rf"\b{re.escape(name)}\b", " ", normalized)
            if count:
                subjects.add((base, None))
        else:
            suffixes = "|".join(ROMAN_TO_INT)
            pattern = rf"\b{re.escape(base)}\s+({suffixes})\b"
            subjects.update((base, ROMAN_TO_INT[match]) for match in re.findall(pattern, normalized))
            normalized = re.sub(pattern, " ", normalized)

    topics = {name for name, pattern in _VARIANT_TOPICS.items() if re.search(pattern, normalized)}
    # Los años y cuatrimestres se verifican por separado, con sus ordinales equivalentes.
    unit = r"(?:a(?:n|ni)o|cuatrimestre|cuatri|semestre)"
    for ordinal in curriculum.ORDINALS:
        normalized = re.sub(rf"\b(?:{ordinal})[.°ºª]*\s+{unit}\b|\b{unit}\s+(?:nro\.?\s*)?(?:{ordinal})\b", " ", normalized)
    numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", normalized))
    return topics, subjects, numbers


def _compatible_variant(question, candidate, *, reformulation=False, decomposition=False, history=(), hypothetical=False):
    if re.search(r"universidad nacional (?!de la rioja\b)", _normalize_text(candidate)):
        return False
    for unit in ("year", "term"):
        original_period = curriculum.period(question, unit)
        if (original_period or not reformulation) and original_period != curriculum.period(candidate, unit):
            return False
    original = set(curriculum.careers(question))
    new = set(curriculum.careers(candidate))
    if new and (original or decomposition) and not new.issubset(original):
        return False

    original_details = _variant_details(question)
    candidate_details = _variant_details(candidate)
    # Una referencia elíptica puede recuperar elementos de la última consulta explícita.
    previous = next((msg["content"] for msg in reversed(history) if msg["role"] == "user"), "")
    contextual_details = _variant_details(previous) if previous else (set(), set(), set())
    for original_items, new_items, contextual_items in zip(original_details, candidate_details, contextual_details):
        if hypothetical:
            continue
        if decomposition:
            if not new_items.issubset(original_items):
                return False
        elif not original_items.issubset(new_items) or not new_items.issubset(original_items or contextual_items):
            return False
    if hypothetical:
        original_topics, original_subjects, _ = original_details
        new_topics, new_subjects, _ = candidate_details
        if "correlativas" in original_topics and re.search(
            r"\b(?:requiere|exige)\s+(?:haber\s+)?(?:aprobar|regularizar|aprobado|regularizado)\b",
            _normalize_text(candidate),
        ):
            new_topics.add("correlativas")
        if original_topics and not original_topics.intersection(new_topics):
            return False
        if original_subjects and not original_subjects.issubset(new_subjects):
            return False
    return True


def decompose_query(
    question: str,
    base_url: str,
    model: str,
    timeout: int,
    api_key: str = None,
) -> list:
    """Descompone una pregunta compleja en sub-preguntas simples e independientes."""
    if not _independent_parts(question):
        return []
    prompt = (
        "Analizá la siguiente pregunta sobre planes de estudios de la UNLaR.\n"
        "Si pregunta por UNA SOLA materia o un solo dato, devolvé la pregunta original tal cual.\n"
        "Si pregunta por VARIAS materias o varios datos distintos, separá en una sub-pregunta por cada materia o dato pedido (máximo 4).\n"
        "Las sub-preguntas deben ser sobre correlativas, materias, régimen de cursado, etc. NO inventes preguntas sobre temas que no se mencionan.\n"
        "Devolvé SOLO las preguntas, una por línea, sin numeración ni explicaciones.\n\n"
        "EJEMPLO 1 (simple, devolver sin cambios):\n"
        "PREGUNTA: ¿Qué correlativas tiene Cálculo Numérico?\n"
        "SUB-PREGUNTAS:\n"
        "¿Qué correlativas tiene Cálculo Numérico?\n\n"
        "EJEMPLO 2 (compleja, separar por materia):\n"
        "PREGUNTA: ¿Qué correlativas tienen Análisis Matemático II y Cálculo Numérico de Ing. en Sistemas?\n"
        "SUB-PREGUNTAS:\n"
        "¿Qué correlativas tiene Análisis Matemático II de Ingeniería en Sistemas?\n"
        "¿Qué correlativas tiene Cálculo Numérico de Ingeniería en Sistemas?\n\n"
        f"PREGUNTA: {question}\n\nSUB-PREGUNTAS:"
    )
    messages = [
        {"role": "system", "content": "Desponés preguntas complejas sobre planes de estudios universitarios en sub-preguntas simples."},
        {"role": "user", "content": prompt},
    ]
    raw = call_lmstudio_chat(
        messages, base_url=base_url, model=model,
        temperature=0.1, timeout=timeout, max_tokens=300, api_key=api_key
    )
    sub_queries = []
    # Una descomposición puede seleccionar partes de la pregunta; nunca agregar
    # materias, propiedades o entidades que no aparecían en el pedido.
    def terms(text):
        words = re.findall(r"\w+", _normalize_text(text))
        return {w.rstrip("s") for w in words if len(w) > 3}

    allowed = terms(question) | terms("cuál cuáles tiene tienen para sobre materia asignatura carrera UNLaR universidad nacional de la rioja")
    question_careers = curriculum.careers(question)
    for career in question_careers:
        allowed.update(terms(curriculum.CAREERS[career][0]))
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-•*]|\d+[.)-])?\s*(?:PREGUNTA:\s*)?", "", line, flags=re.I).strip()
        if len(line) < 10 or not _compatible_variant(question, line, decomposition=True):
            continue
        if terms(line) - allowed or line == question or line in sub_queries:
            continue
        if question_careers and not curriculum.careers(line):
            line += " (" + ", ".join(curriculum.CAREERS[k][0] for k in question_careers) + ")"
        sub_queries.append(line)
    return sub_queries[:4] if len(sub_queries) >= 2 else []


def build_rag_user_message(query: str, retrieved: list, *, original: str | None = None) -> str:
    """Arma el mensaje de usuario con el contexto recuperado + la pregunta,
    para mandarlo como el último mensaje 'user' del chat."""
    context_blocks = []
    for i, (doc, meta, _dist) in enumerate(retrieved, start=1):
        fuente = meta.get("source", "desconocido")
        context_blocks.append(f"--- FRAGMENTO {i} (Fuente: {fuente}) ---\n{doc}")
    context = "\n\n".join(context_blocks)
    search_context = f"Consulta de búsqueda: {query}\n" if original and original != query else ""
    return (
        f"CONTEXTO RECUPERADO DE LA BASE DE DATOS:\n\n{context}\n\n"
        f"{search_context}PREGUNTA DEL USUARIO: {original or query}\n\n"
        f"Respondé a la PREGUNTA DEL USUARIO utilizando únicamente la información relevante del CONTEXTO RECUPERADO anterior. Respetá la carrera, el año y el cuatrimestre solicitados. Si falta un dato, indicalo sin estimaciones. Los títulos del índice no describen el perfil. Citá el número de fragmento."
        " Si la evidencia marca discrepancias de correlativas, conservá la distinción entre las referencias verificadas y las que figuran como no verificadas."
    )


def call_lmstudio_chat(
    messages: list,
    base_url: str,
    model: str,
    temperature: float,
    timeout: int,
    max_tokens: int | None = None,
    api_key: str | None = None,
) -> str:
    """Llamada genérica al endpoint /v1/chat/completions (OpenAI-compatible).

    Funciona con LMStudio (local) y con cualquier proveedor que implemente la
    API de OpenAI: Groq, OpenRouter, Together AI, OpenAI, etc.
    Si `api_key` es None o string vacío, no se manda header de autorización
    (compatible con LMStudio local que no requiere auth).
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise LMStudioError(
            f"No se pudo conectar al proveedor LLM en {url}.\n"
            f"Verificá la URL, tu conexión a internet, y que el servidor esté activo."
        )
    except requests.exceptions.ReadTimeout:
        raise LMStudioError(
            f"El proveedor LLM no respondió en {timeout}s.\n"
            f"Probá aumentar el timeout o usar un modelo más rápido."
        )
    except requests.exceptions.HTTPError as e:
        status = getattr(response, 'status_code', '?')
        body = getattr(response, 'text', '')[:500]
        if status == 401:
            raise LMStudioError(
                f"API Key inválida o no autorizada (HTTP 401).\n"
                f"Verificá la API Key ingresada en el sidebar."
            )
        elif status == 429:
            raise LMStudioError(
                f"Rate limit alcanzado (HTTP 429). Esperá un momento y volvé a intentar.\n"
                f"En planes gratuitos, el límite de requests por minuto es bajo."
            )
        else:
            raise LMStudioError(f"Error HTTP {status}: {e}\nRespuesta: {body}")

    data = response.json()
    return data["choices"][0]["message"]["content"]



def _is_simple_chitchat(question: str) -> bool:
    """
    Detecta de forma rápida si la pregunta es un saludo, agradecimiento, despedida
    o una pregunta meta sobre las capacidades del asistente, para evitar llamar
    innecesariamente al LLM router y reducir latencia o falsos enrutamientos.
    """
    q = _normalize_text(question.strip())
    q = re.sub(r"[^\w\s]", "", q).strip()
    
    chitchat_phrases = {
        "hola", "buenas", "buen dia", "buenas tardes", "buenas noches",
        "gracias", "muchas gracias", "muchisimas gracias", "ok", "listo",
        "entendido", "genial", "perfecto", "excelente", "chau", "adios",
        "hasta luego", "nos vemos", "gracias chau", "ok gracias",
        "quien sos", "que sos", "como funcionas", "ayuda", "help",
        "que podes hacer", "que haces", "que podes responder", "que respondes",
        "que tipo de preguntas podes responderme", "que tipo de preguntas podes responder",
        "que preguntas te puedo hacer", "que preguntas puedo hacer",
        "que podes contestar", "que contestas"
    }
    if q in chitchat_phrases:
        return True
        
    # Coincidencias parciales por regex para variaciones
    meta_patterns = [
        r"^que (?:tipo de )?preguntas (?:puedo|podes|te puedo|me podes)",
        r"^que (?:puedes|podes|haces|hace) (?:hacer|responder|contestar)",
        r"^ayuda\b",
        r"^quien (?:eres|sos)\b"
    ]
    for pattern in meta_patterns:
        if re.search(pattern, q):
            return True
            
    return False


VALID_STRATEGIES = {"direct", "decompose", "multi_query", "hyde"}

def _parse_router_response(raw: str, fallback_question: str, history=()) -> tuple[bool, str, str, str]:
    """Parsea la respuesta del router con resiliencia a variaciones de formato
    y limpieza de markdown/comillas.
    Devuelve: (necesita_retrieval, pregunta, strategy, reason)
    """
    m_retrieval = re.search(r"RETRIEVAL:\s*(SI|SÍ|NO)", raw, re.IGNORECASE)
    m_pregunta = re.search(r"(?:PREGUNTA|REFORMULACION|CONSULTA|PREGUNTA REFORMULADA):\s*(.+)", raw, re.IGNORECASE | re.DOTALL)
    m_strategy = re.search(r"ESTRATEGIA:\s*(\w+)", raw, re.IGNORECASE)
    m_reason = re.search(r"RAZON:\s*(.+)", raw, re.IGNORECASE)

    # Parse strategy
    strategy = "direct"
    if m_strategy:
        candidate = m_strategy.group(1).strip().lower()
        if candidate in VALID_STRATEGIES:
            strategy = candidate

    # Parse reason
    reason = ""
    if m_reason:
        reason = m_reason.group(1).strip().splitlines()[0].strip()

    # Si la razón indica explícitamente que la pregunta está fuera del dominio, forzar RETRIEVAL: NO
    reason_lower = reason.lower()
    is_out_of_domain = any(
        kw in reason_lower
        for kw in ["ajena", "ajeno", "fuera del dominio", "no pertenece", "no relacionado", "no requiere buscar"]
    )

    if not m_retrieval:
        return (False if is_out_of_domain else True), fallback_question, strategy, reason

    necesita_retrieval = m_retrieval.group(1).upper().startswith("S")
    if is_out_of_domain:
        necesita_retrieval = False

    if not necesita_retrieval:
        return False, fallback_question, "direct", reason or "no necesita buscar"

    if m_pregunta:
        pregunta = m_pregunta.group(1).strip().splitlines()[0].strip()
        # Limpiar comillas y markdown (*, `, ", ')
        pregunta = re.sub(r'^["\'«`*]+|["\'»`*]+$', "", pregunta).strip()
        # Limpiar aclaraciones entre paréntesis al final (ej. "(reformulada)")
        pregunta = re.sub(r"\s*\((?:reformulada|no aplica|autocontenida)\)$", "", pregunta, flags=re.IGNORECASE).strip()
        if pregunta and pregunta.lower() != "(no aplica)":
            if not _compatible_variant(fallback_question, pregunta, reformulation=True, history=history):
                return True, fallback_question, "direct", "Se descartó una reformulación incompatible."
            if strategy == "decompose" and not _independent_parts(fallback_question):
                strategy, reason = "direct", "Una sola pregunta con filtros."
            return True, pregunta, strategy, reason

    return True, fallback_question, strategy, reason


def route_query(
    history: list,
    question: str,
    base_url: str,
    model: str,
    timeout: int,
    api_key: str = None,
) -> tuple[bool, str, str, str]:
    """
    Decide si la pregunta nueva necesita retrieval en ChromaDB y, si lo
    necesita, la reformula como pregunta autocontenida usando el historial.
    También decide la estrategia de búsqueda óptima (Adaptive RAG).
    """
    if curriculum.history_intent(question):
        return False, question, "direct", "consulta sobre el historial"
    q_low = question.lower()
    # Forzado de búsqueda mediante límites de palabras clave inequívocas del dominio RAG
    # Evita falsos positivos en saludos o consultas informales ("hola, quería consultar...")
    import re as _re
    force_patterns = [
        r"\bdocumento[s]?\b",
        r"\bbase\s+de\s+datos\b",
        r"\bbd\b",
        r"\barchivo[s]?\b",
        r"\bpdf[s]?\b",
        r"\bbuscar\s+en\s+los\s+documentos\b",
        r"\bconsultar\s+en\s+los\s+documentos\b",
        r"\bconsultar\s+en\s+la\s+base\b"
    ]
    force_retrieval = any(_re.search(pattern, q_low) for pattern in force_patterns)

    if _is_simple_chitchat(question) and not force_retrieval:
        return False, question, "direct", "saludo o chitchat"

    if not history:
        router_messages = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}]
        router_messages.append({"role": "user", "content": f"PREGUNTA NUEVA: {question}"})
        raw = call_lmstudio_chat(
            router_messages, base_url=base_url, model=model,
            temperature=0.0, timeout=timeout, max_tokens=200, api_key=api_key,
        )
        needs, q, strat, reason = _parse_router_response(raw, fallback_question=question)
        if force_retrieval:
            needs = True
            reason = f"Forzado por el usuario ({reason or 'consulta explícita'})"
        return needs, q, strat, reason

    router_messages = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}]
    router_messages.extend(history)
    router_messages.append({"role": "user", "content": f"PREGUNTA NUEVA: {question}"})

    raw = call_lmstudio_chat(
        router_messages, base_url=base_url, model=model,
        temperature=0.0, timeout=timeout, max_tokens=200, api_key=api_key,
    )
    needs, q, strat, reason = _parse_router_response(raw, fallback_question=question, history=history)
    if force_retrieval:
        needs = True
        reason = f"Forzado por el usuario ({reason or 'consulta explícita'})"
    return needs, q, strat, reason
