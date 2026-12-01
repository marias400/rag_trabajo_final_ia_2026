import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import rag_core as rag


class RoutingRegression(unittest.TestCase):
    def test_four_chat_turns(self):
        questions = [
            "cual es el perfil de egrso de ing sistmeas?",
            "que materias tiene el primer cuatrimestre del 2do ano?",
            "cual fue la primer pregunta que te hice?",
            "resumime esta conversacion hasta ahora",
        ]
        history = []
        answers = []
        for question in questions:
            answer = rag.curriculum.resolve(question, history)
            self.assertIsNotNone(answer)
            answers.append(answer)
            history.extend([{"role": "user", "content": question},
                            {"role": "assistant", "content": answer.text}])
        self.assertIn("sistemas con inteligencia artificial", answers[0].text)
        self.assertEqual(answers[0].evidence[0][1]["page"], 12)
        self.assertIn("Programación I, Análisis Matemático III, Física II, Sistemas de Información I, Computación I, Inglés I.", answers[1].text)
        self.assertEqual(answers[2].text, f"Tu primera pregunta fue «{questions[0]}».")
        self.assertEqual(answers[3].text.count("Preguntaste «"), 3)
        self.assertNotIn("caducidad", answers[3].text)

    def test_simple_requests_skip_decomposition(self):
        with patch.object(rag, "call_lmstudio_chat") as model:
            for q in ["que materias tiene el primer cuatrimestre del 2do ano?",
                      "resumime esta conversacion hasta ahora"]:
                self.assertEqual(rag.decompose_query(q, "", "", 1), [])
            model.assert_not_called()
        self.assertEqual(rag.detect_anio_query("primer cuatrimestre del 2do ano"), 2)

    def test_compound_request_only_uses_grounded_parts(self):
        q = "¿Qué correlativas tienen Análisis Matemático II y Cálculo Numérico en Ingeniería en Sistemas?"
        valid = [f"¿Qué correlativas tiene {name} en Ingeniería en Sistemas?"
                 for name in ("Análisis Matemático II", "Cálculo Numérico")]
        invalid = ["¿Qué créditos tiene Física en tercer año?", "¿Cuáles son las materias obligatorias?"]
        with patch.object(rag, "call_lmstudio_chat", return_value="\n".join(valid + invalid)):
            self.assertEqual(rag.decompose_query(q, "", "", 1), valid)
        with patch.object(rag, "call_lmstudio_chat", return_value="\n".join(invalid)):
            self.assertEqual(rag.decompose_query(q, "", "", 1), [])


    def test_variants_keep_the_topic_subject_and_numbers(self):
        question = "¿Qué correlativas tiene Análisis Matemático II de Ingeniería en Sistemas?"
        equivalent = "¿Qué prerrequisitos tiene Análisis Matemático 2 en Ingeniería en Sistemas?"
        drifts = [
            "El perfil de egreso de Ingeniería en Sistemas exige 999 créditos.",
            "¿Qué correlativas tiene Análisis Matemático III en Ingeniería en Sistemas?",
            "¿Qué correlativas tiene Análisis Matemático II de Ingeniería en Sistemas según el plan 1999?",
            "¿Qué correlativas tiene Análisis Matemático II de Ingeniería Mecatrónica?",
            "¿Qué correlativas tiene esa materia de Ingeniería en Sistemas?",
        ]
        for drift in drifts:
            with self.subTest(drift=drift):
                raw = f"RETRIEVAL: SI\nPREGUNTA: {drift}\nESTRATEGIA: multi_query"
                with patch.object(rag, "call_lmstudio_chat", return_value=raw):
                    self.assertEqual(rag.route_query([], question, "", "", 1),
                                     (True, question, "direct", "Se descartó una reformulación incompatible."))
                with patch.object(rag, "call_lmstudio_chat", return_value=drift):
                    self.assertEqual(rag.generate_hyde_document(question, "", "", 1), "")
        with patch.object(rag, "call_lmstudio_chat", return_value="\n".join([equivalent, *drifts])):
            self.assertEqual(rag.generate_multi_queries(question, "", "", 1), [equivalent])
        hyde = ("Los prerrequisitos de Análisis Matemático II de Ingeniería en Sistemas "
                "se indican en la sección de correlatividades del plan de estudios.")
        with patch.object(rag, "call_lmstudio_chat", return_value=hyde):
            self.assertEqual(rag.generate_hyde_document(question, "", "", 1), hyde)

    def test_decomposition_accepts_equivalent_career_names(self):
        question = ("¿Qué correlativas tienen Análisis Matemático II y "
                    "Cálculo Numérico de Ing. en Sistemas?")
        valid = [
            "¿Qué correlativas tiene Análisis Matemático II de Ingeniería en Sistemas?",
            "¿Qué correlativas tiene Cálculo Numérico de Ingeniería en Sistemas de Información?",
        ]
        wrong_career = valid[0].replace("Ingeniería", "Licenciatura")
        raw = "\n".join([wrong_career, *valid])
        with patch.object(rag, "call_lmstudio_chat", return_value=raw):
            self.assertEqual(rag.decompose_query(question, "", "", 1), valid)

    def test_hyde_accepts_concrete_correlative_requirements(self):
        question = "Correlativas de Análisis Matemático II de Ingeniería en Sistemas"
        accepted = ("En Ingeniería en Sistemas, Análisis Matemático II "
                    "requiere aprobar Análisis Matemático I.")
        rejected = [
            "En Ingeniería en Sistemas, Análisis Matemático II requiere 120 horas.",
            "En Ingeniería en Sistemas, Análisis Matemático III requiere aprobar Análisis Matemático I.",
            accepted.replace("Ingeniería en Sistemas", "Ingeniería Mecatrónica"),
        ]
        with patch.object(rag, "call_lmstudio_chat", return_value=accepted):
            self.assertEqual(rag.generate_hyde_attempt(question, "", "", 1), (accepted, None))
        for draft in rejected:
            with self.subTest(draft=draft), patch.object(rag, "call_lmstudio_chat", return_value=draft):
                self.assertEqual(rag.generate_hyde_document(question, "", "", 1), "")

    def test_router_reformulates_a_follow_up_from_history(self):
        question = "¿Y sus correlativas?"
        history = [{"role": "user", "content": "¿Qué régimen tiene Cálculo Numérico en Ingeniería en Sistemas?"}]
        expanded = "¿Qué correlativas tiene Cálculo Numérico en Ingeniería en Sistemas?"
        raw = f"RETRIEVAL: SI\nPREGUNTA: {expanded}\nESTRATEGIA: direct"
        with patch.object(rag, "call_lmstudio_chat", return_value=raw) as model:
            self.assertEqual(rag.route_query(history, question, "", "", 1)[:3],
                             (True, expanded, "direct"))
            model.assert_called_once()
        with patch.object(rag, "call_lmstudio_chat", return_value=raw):
            self.assertEqual(rag.route_query([], question, "", "", 1)[:3],
                             (True, question, "direct"))

    def test_decomposition_can_select_a_topic_without_changing_the_subject(self):
        question = "¿Qué correlativas y régimen tiene Física II en Ingeniería en Sistemas?"
        parts = [
            "¿Qué correlativas tiene Física II en Ingeniería en Sistemas?",
            "¿Qué régimen tiene Física II en Ingeniería en Sistemas?",
        ]
        with patch.object(rag, "call_lmstudio_chat",
                          return_value="\n".join([*parts, parts[0].replace("Física II", "Física III")])):
            self.assertEqual(rag.decompose_query(question, "", "", 1), parts)
