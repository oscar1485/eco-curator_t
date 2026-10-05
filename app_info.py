"""Datos del proyecto que muestra la pestana "Acerca de". Actualizar aqui el DOI y la cita cuando se publiquen."""
REPOSITORIO = "https://github.com/oscar1485/eco-curator_t"
DOI = ""                 # p. ej. "10.5281/zenodo.1234567"; vacio mientras no exista
VERSION = "1.0.0"
CONTACTO = "oscar.diaz@campusucc.edu.co"
LICENCIA = "MIT"

TITULO = {
    "es": "Eco-Curator: curación reproducible de imágenes de aves de ciencia ciudadana y su efecto sobre lo que aprende un clasificador de grano fino",
    "en": "Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns",
}
ESTADO_ARTICULO = {"es": "Manuscrito en preparación.", "en": "Manuscript in preparation."}

AUTORES = [   # (nombre, institucion)
    ("Oscar Augusto Díaz Triana", "Universidad Cooperativa de Colombia, Ibagué, Colombia"),
    ("Fernando Gutiérrez Portela", "Universidad Cooperativa de Colombia, Ibagué, Colombia"),
    ("Carlos G. Hidalgo S.", "Universidad de San Buenaventura, Cali, Colombia"),
    ("Carlos M. Paredes", "Universidad de San Buenaventura, Cali, Colombia"),
]

FINANCIACION = {
    "es": "Universidad Cooperativa de Colombia, proyecto INV3636, «Desarrollo de un sistema de clasificación multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando la sensibilización ambiental en escuelas municipales».",
    "en": "Universidad Cooperativa de Colombia, project INV3636, “Desarrollo de un sistema de clasificación multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando la sensibilización ambiental en escuelas municipales”.",
}


def cita(idioma):
    autores = "Díaz Triana, O.A.; Gutiérrez Portela, F.; Hidalgo S., C.G.; Paredes, C.M."
    donde = f"https://doi.org/{DOI}" if DOI else REPOSITORIO
    return f"{autores} Eco-Curator (v{VERSION}), 2026. {donde}"
