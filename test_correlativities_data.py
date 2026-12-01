import json
import sys
import unittest
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

ROOT = Path(__file__).resolve().parent
spec = spec_from_file_location("correlativities_to_chunks", ROOT / "scripts/02_correlativities_to_chunks.py")
chunker = module_from_spec(spec)
spec.loader.exec_module(chunker)


class MecatronicsPrerequisiteIntegrity(unittest.TestCase):
    def test_official_catalog_and_verified_edges(self):
        source = json.loads((ROOT / "data/structured/correlatividades_ing_mecatronica_2024.json").read_text())
        subjects = source["asignaturas"]
        by_id = {item["n"]: item for item in subjects}
        self.assertEqual(len(subjects), 51)
        self.assertEqual([x["codigo"] for x in subjects], [f"EIM{i:02d}" for i in range(1, 52)])
        self.assertEqual({year: sum(x["anio"] == year for x in subjects) for year in range(1, 6)},
                         {1: 9, 2: 10, 3: 10, 4: 12, 5: 10})
        self.assertEqual(by_id[39]["nombre"], "Redes de Comunicaciones Industriales")
        self.assertEqual(by_id[47]["nombre"], "Gestión Ambiental")
        self.assertEqual(by_id[50]["nombre"], "Práctica Profesional Supervisada")
        self.assertEqual(by_id[50]["aprobada_para_rendir_final"], [46, 47, 48, 49])
        self.assertEqual(by_id[51]["nombre"], "Proyecto de Ingeniería Mecatrónica")
        self.assertEqual(by_id[51]["aprobada_para_rendir_final"], [50])

        all_ids = set(by_id)
        for item in subjects:
            for field in ("regular_para_cursar", "aprobada_para_rendir_final"):
                self.assertTrue(set(item[field]) <= all_ids, (item["codigo"], field, item[field]))
        # Official PDF text extraction renders this row as “17.24”. It is preserved
        # as unresolved metadata instead of being silently parsed as two IDs.
        org = by_id[34]
        self.assertEqual(org["correlativas_texto_fuente"], "17.24")
        self.assertEqual(org["regular_para_cursar"], [])
        self.assertEqual(org["regular_para_cursar_no_verificadas"], [17, 24])

    def test_generated_mecatronics_chunks_match_complete_catalog(self):
        source = json.loads((ROOT / "data/structured/correlatividades_ing_mecatronica_2024.json").read_text())
        subjects = {item["n"]: item for item in source["asignaturas"]}
        names = {n: item["nombre"] for n, item in subjects.items()}
        generated = chunker.build_chunk_text(subjects[50], names, source["carrera"], source["plan"])
        self.assertIn("EIM50", generated)
        org = chunker.build_chunk_text(subjects[34], names, source["carrera"], source["plan"])
        self.assertEqual(org.count("pendientes de verificación"), 2)
        self.assertNotIn("no tiene correlativas", org)
        self.assertIn("APROBADA): 46 (Higiene y Seguridad Industrial), 47 (Gestión Ambiental), 48 (Legislación y Ética Profesional), 49 (Automatización y Datos en Tiempo Real).", generated)

        separate = json.loads((ROOT / "data/processed/chunks_correlatividades_ing_mecatronica_2024.json").read_text())
        aggregate = json.loads((ROOT / "data/processed/chunks_correlatividades.json").read_text())
        for chunks in (separate, aggregate):
            records = [x for x in chunks if "234/23" in x.get("source", "")]
            self.assertEqual(sum("_correlativa_" in x["id"] for x in records), 51)
            pps = next(x for x in records if x["id"].endswith("_correlativa_50"))
            self.assertEqual(pps["text"], generated)
            year5 = next(x for x in records if x["id"].endswith("_anio_05"))
            self.assertIn("10 asignaturas", year5["text"])
            self.assertIn("Proyecto de Ingeniería Mecatrónica (N° 51)", year5["text"])


if __name__ == "__main__":
    unittest.main()
