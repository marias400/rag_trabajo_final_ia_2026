import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import curriculum_answers as curriculum


class CurriculumAnswersTests(unittest.TestCase):
    def test_profile_ocr_fixes(self):
        history = []
        license_profile = curriculum.resolve(
            "¿Cuál es el perfil profesional de la Licenciatura en Sistemas de Información?", history
        )
        mechatronics_profile = curriculum.resolve(
            "¿Cuál es el perfil profesional de Ingeniería Mecatrónica?", history
        )
        self.assertIn("calidad de vida en general", license_profile.text)
        self.assertNotIn("vidą", license_profile.text)
        self.assertIn("campos disciplinarios", mechatronics_profile.text)
        self.assertNotIn("disciplińarios", mechatronics_profile.text)

    def test_user_reply_after_clarification_selects_career(self):
        history = [
            {"role": "user", "content": "¿Qué materias tiene en primer año?"},
            {"role": "assistant", "content": "¿De qué carrera querés la información?"},
        ]
        answer = curriculum.resolve("Ingeniería Mecatrónica", history)
        self.assertEqual(answer.mode, "Consulta al plan estructurado")
        self.assertIn("Ingeniería Mecatrónica", answer.text)
        self.assertIn("Análisis Matemático I", answer.text)

    def test_year_outside_plan_explains_available_years(self):
        answer = curriculum.resolve("¿Qué materias tiene Ingeniería Mecatrónica en sexto año?", [])
        self.assertEqual(answer.mode, "Período fuera del plan")
        self.assertIn("no incluye el 6.º año", answer.text)
        self.assertIn("1, 2, 3, 4, 5", answer.text)
        self.assertNotIn("no registra materias", answer.text)


if __name__ == "__main__":
    unittest.main()
