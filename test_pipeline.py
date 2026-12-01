"""Prueba de integración de la CLI con ChromaDB local y transporte HTTP simulado."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import rag_core


class PipelineIntegration(unittest.TestCase):
    def test_cli_asks_for_career_before_calling_the_model(self):
        cli = str(ROOT / "scripts" / "05_rag_query.py")
        output = StringIO()
        argv = [cli, "--query", "¿Qué correlativas tiene Cálculo Numérico?", "--agent"]
        with patch.object(sys, "argv", argv), redirect_stdout(output), patch.object(
            rag_core.requests, "post"
        ) as post:
            runpy.run_path(cli, run_name="__main__")

        post.assert_not_called()
        self.assertIn(rag_core.curriculum.CAREER_PROMPT, output.getvalue())

    def test_cli_abstains_if_search_returns_no_evidence(self):
        cli = str(ROOT / "scripts" / "05_rag_query.py")
        output = StringIO()
        argv = [cli, "--query", "¿Cuál es el perfil de egreso?", "--db_path", "otra_base"]
        with patch.object(sys, "argv", argv), redirect_stdout(output), patch.object(
            rag_core, "retrieve_chunks", return_value=[]
        ) as retrieve, patch.object(rag_core.requests, "post") as post:
            runpy.run_path(cli, run_name="__main__")

        retrieve.assert_called_once()
        post.assert_not_called()
        self.assertIn(rag_core.NO_EVIDENCE_MESSAGE, output.getvalue())

    def test_cli_router_multiquery_hybrid_reranker_and_generation(self):
        question = "¿Qué correlativas tiene Cálculo Numérico en Ingeniería en Sistemas?"
        variants = [
            "Materias previas de Cálculo Numérico en Ingeniería en Sistemas",
            "Requisitos para cursar Cálculo Numérico en Ingeniería en Sistemas",
        ]
        replies = [
            f"RETRIEVAL: SI\nPREGUNTA: {question}\nESTRATEGIA: multi_query\nRAZON: prueba",
            "\n".join(variants),
            "Respuesta de prueba con el contexto recuperado.",
        ]
        responses = []
        for reply in replies:
            response = Mock()
            response.json.return_value = {"choices": [{"message": {"content": reply}}]}
            responses.append(response)

        cli = str(ROOT / "scripts" / "05_rag_query.py")
        argv = [cli, "--query", question, "--agent", "--hybrid", "--show_prompt",
                "--reranker", "BAAI/bge-reranker-v2-m3", "--db_path", str(ROOT / "chroma_db")]
        output = StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(output), patch.object(
            rag_core.requests, "post", side_effect=responses
        ) as post:
            runpy.run_path(cli, run_name="__main__")

        self.assertEqual(post.call_count, 3)
        self.assertIn("[multi_query] 2 variantes:", output.getvalue())
        final_message = post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertIn(question, final_message)
        first_fragment = final_message.split("--- FRAGMENTO 2", 1)[0]
        self.assertIn("Ordenanza CS N° 232/23", first_fragment)
        self.assertIn("Correlativas para cursar Cálculo Numérico", first_fragment)
        self.assertIn(replies[-1], output.getvalue())


if __name__ == "__main__":
    unittest.main()
