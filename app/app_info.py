"""Datos del proyecto que muestra la pestana "Acerca de". Actualizar aqui el DOI y la cita cuando se publiquen."""
REPOSITORIO = "https://github.com/oscar1485/eco-curator_t"
DOI = "10.5281/zenodo.23165920"
VERSION = "1.3.0"
CONTACTO = "oscar.diaz@campusucc.edu.co"
LICENCIA = "MIT"

TITULO = {
    "es": "Eco-Curator: curación reproducible de imágenes de aves de ciencia ciudadana y su efecto sobre lo que aprende un clasificador de grano fino",
    "en": "Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns",
}
ESTADO_ARTICULO = {"es": "Animals 2027, 17(1), 45. https://doi.org/10.3390/ani0004745623", "en": "Animals 2027, 17(1), 45. https://doi.org/10.3390/ani0004745623"}

AUTORES = [   # (nombre, institucion)
    ("Oscar Augusto Diaz Triana", "Universidad Cooperativa de Colombia, Ibagué, Colombia"),
    ("Fernando Gutierrez Portela", "Universidad Cooperativa de Colombia, Ibagué, Colombia"),
    ("Nelly Clavijo Bustos", "Universidad Cooperativa de Colombia, Ibagué, Colombia"),
    ("Carlos Andres Diaz Santacruz", "Universidad de Ibagué, Ibagué, Colombia"),
    ("Carlos Giovanny Hidalgo Suarez", "Universidad de San Buenaventura, Cali, Colombia"),
    ("Carlos M. Paredes", "Universidad de San Buenaventura, Cali, Colombia"),
]

FINANCIACION = {
    "es": "Comité de Investigaciones (CONADI) de la Universidad Cooperativa de Colombia, proyecto ID3636, «Desarrollo de un sistema de clasificación multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando la sensibilización ambiental en escuelas municipales».",
    "en": "Research Committee (CONADI) of the Universidad Cooperativa de Colombia, project ID3636, “Desarrollo de un sistema de clasificación multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando la sensibilización ambiental en escuelas municipales”.",
}


def cita(idioma):
    return ("Diaz Triana, O.A.; Gutierrez Portela, F.; Clavijo Bustos, N.; Diaz Santacruz, C.A.; Hidalgo Suarez, C.G.; Paredes, C.M. Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns. Animals 2027, 17(1), 45. https://doi.org/10.3390/ani0004745623")
