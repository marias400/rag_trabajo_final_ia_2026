"""Regresiones de búsqueda en la colección local del plan."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import rag_core


class SearchRelevanceTests(unittest.TestCase):
    def test_clarification_and_career_follow_up(self):
        question = "¿Qué correlativas tiene Cálculo Numérico?"
        prompt = rag_core.curriculum.CAREER_PROMPT
        self.assertEqual(rag_core.prepare_retrieval_question(question, []), (question, prompt))
        history = [{"role": "user", "content": question}, {"role": "assistant", "content": prompt}]
        self.assertEqual(rag_core.prepare_retrieval_question("Sistemas", history), ("Sistemas", prompt))
        self.assertEqual(rag_core.prepare_retrieval_question("Licenciatura", history), ("Licenciatura", prompt))
        scoped_history = [
            {"role": "user", "content": "¿Qué correlativas tiene Física II en Sistemas?"},
            {"role": "assistant", "content": prompt},
        ]
        self.assertEqual(
            rag_core.prepare_retrieval_question("Ingeniería Mecatrónica", scoped_history),
            ("Ingeniería Mecatrónica", prompt),
        )
        resolved, message = rag_core.prepare_retrieval_question("Ing. en Sistemas", history)
        self.assertIsNone(message)
        self.assertIn(question, resolved)
        self.assertEqual(rag_core.curriculum.careers(resolved), ["ing_sistemas"])
        established = [{"role": "user", "content": "Perfil profesional de Ingeniería Mecatrónica"}]
        resolved, message = rag_core.prepare_retrieval_question(question, established)
        self.assertIsNone(message)
        self.assertEqual(rag_core.curriculum.careers(resolved), ["ing_mecatronica"])

    def test_bundled_search_rejects_unsupported_queries(self):
        search = (str(ROOT / "chroma_db"), "curriculum", "paraphrase-multilingual-MiniLM-L12-v2", 5)
        for query in (
            "zzz qqq",
            "zzz qqq no existe materia",
            "¿Quién fue Napoleón?",
            "¿Qué correlativas tiene Materia Inventada 999 en Ingeniería en Sistemas?",
            "Física II",
        ):
            for hybrid in (False, True):
                with self.subTest(query=query, hybrid=hybrid):
                    self.assertEqual(rag_core.retrieve_chunks(query, *search, use_hybrid=hybrid), [])
        self.assertEqual(rag_core.retrieve_with_multi_query(
            ["zzz qqq", "Cálculo Numérico en Ingeniería en Sistemas"], *search, use_hybrid=True,
        ), [])
        for query in (
            "Cálculo Numérico en Ingeniería en Sistemas",
            "Física II en Ingeniería Mecatrónica",
            "perfil de egreso",
            "materias segundo año sistemas",
            "Correlativas de Ingeniería en Sistemas",
        ):
            for hybrid in (False, True):
                with self.subTest(query=query, hybrid=hybrid):
                    self.assertTrue(rag_core.retrieve_chunks(query, *search, use_hybrid=hybrid))


if __name__ == "__main__":
    unittest.main()
