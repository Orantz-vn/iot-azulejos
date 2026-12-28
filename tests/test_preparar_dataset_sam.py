import unittest
from pathlib import Path

from entrenamiento.dataset.preparar_dataset_sam import ObjetoEtiquetado, dividir_por_video


def crear_objetos(conteos: dict[str, dict[str, int]]) -> list[ObjetoEtiquetado]:
    objetos = []
    for video, clases in conteos.items():
        for clase, cantidad in clases.items():
            objetos.extend(
                ObjetoEtiquetado(Path("sintetica.jpg"), video, indice, clase, (0, 0, 1, 1))
                for indice in range(cantidad)
            )
    return objetos


class PruebasDivisionPorVideo(unittest.TestCase):
    def setUp(self):
        self.objetos = crear_objetos(
            {
                "video_a": {"bueno": 10, "defectuoso": 3},
                "video_b": {"bueno": 4, "defectuoso": 1},
                "video_c": {"bueno": 3, "defectuoso": 2},
                "video_reservado": {"bueno": 2, "defectuoso": 1},
            }
        )

    def test_reserva_videos_completos_y_separa_train_validacion(self):
        particiones = dividir_por_video(self.objetos, {"video_reservado"})

        self.assertEqual(particiones["video_reservado"], "prueba")
        videos_train = {video for video, particion in particiones.items() if particion == "train"}
        videos_validacion = {
            video for video, particion in particiones.items() if particion == "validacion"
        }
        self.assertTrue(videos_train)
        self.assertTrue(videos_validacion)
        self.assertFalse(videos_train & videos_validacion)
        self.assertNotIn("video_reservado", videos_train | videos_validacion)

        for particion in ("train", "validacion", "prueba"):
            clases = {
                objeto.clase
                for objeto in self.objetos
                if particiones[objeto.video] == particion
            }
            self.assertEqual(clases, {"bueno", "defectuoso"})

    def test_rechaza_videos_reservados_inexistentes(self):
        with self.assertRaisesRegex(ValueError, "no encontrados"):
            dividir_por_video(self.objetos, {"video_inexistente"})

    def test_rechaza_prueba_sin_ambas_clases(self):
        objetos = crear_objetos(
            {
                "video_a": {"bueno": 3, "defectuoso": 1},
                "video_b": {"bueno": 2, "defectuoso": 1},
                "video_solo_buenos": {"bueno": 2},
            }
        )
        with self.assertRaisesRegex(ValueError, "prueba deben contener ambas clases"):
            dividir_por_video(objetos, {"video_solo_buenos"})

    def test_sin_prueba_conserva_solo_train_y_validacion(self):
        particiones = dividir_por_video(self.objetos)
        self.assertEqual(set(particiones.values()), {"train", "validacion"})


if __name__ == "__main__":
    unittest.main()
